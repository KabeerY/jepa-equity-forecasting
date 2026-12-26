from __future__ import annotations

import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from worldline_models.revision.baselines import NormalForecast, fit_correlations
from worldline_models.revision.data import file_hash, load_data, object_hash, write_json
from worldline_models.revision.experiment import _metrics
from worldline_models.revision.metrics import query_bank

from .inputs import TemporalInputs
from .network import (
    TemporalModel,
    make_teacher,
    observable_loss,
    training_loss,
    update_teacher,
)


def code_hash() -> str:
    package = Path(__file__).parent
    files = list(package.glob("*.py")) + list((package.parent / "revision").glob("*.py"))
    return object_hash({str(p.relative_to(package.parent)): file_hash(p) for p in sorted(files)})


def seed_all(seed: int, threads: int) -> None:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def cpu_state(model: torch.nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def save_checkpoint(path: Path, payload: dict) -> None:
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


@torch.no_grad()
def selection_score(model: TemporalModel, bank: TemporalInputs, arm: str, batch_size: int) -> float:
    model.eval()
    ids = bank.data.split_ids("selection")
    total = 0.0
    revised = arm in {"B", "D"}
    prefix = "revised" if revised else "initial"
    for offset in range(0, len(ids), batch_size):
        selected = ids[offset : offset + batch_size]
        batch = bank.batch(selected)
        out = model(batch, revised=revised)
        total += float(
            observable_loss(out[prefix + "_mean"], out[prefix + "_sigma"], batch["target"]).cpu()
        ) * len(selected)
    model.train()
    return total / len(ids)


def _identity(config: dict, dataset: Path, arm: str, seed: int) -> dict:
    return {
        "config_sha256": object_hash(config),
        "code_sha256": code_hash(),
        "data_manifest_sha256": file_hash(dataset / "manifest.json"),
        "arm": arm,
        "seed": seed,
    }


def train(
    config: dict,
    dataset: Path,
    output: Path,
    arm: str,
    seed: int,
    device: str = "cpu",
    *,
    resume: bool = False,
    stop_after_steps: int | None = None,
) -> dict:
    if arm not in {"A", "B", "C", "D"}:
        raise ValueError("Invalid training arm")
    if config["epochs"] < 1 or config["batch_size"] < 2:
        raise ValueError("Require positive epochs and a batch size of at least two")
    seed_all(seed, config["cpu_threads"])
    identity = _identity(config, dataset, arm, seed)
    manifest_file = output / "manifest.json"
    previous = None
    if output.exists() and any(output.iterdir()):
        if not resume or not manifest_file.exists():
            raise FileExistsError(f"Refusing to overwrite {output}; use matching --resume")
        previous = json.loads(manifest_file.read_text())
        if previous["identity"] != identity:
            raise ValueError("Resume identity mismatch: code, config, data, arm or seed changed")
        if previous["device"] != device or previous["torch"] != torch.__version__:
            raise ValueError(
                "Cross-device/version continuation requires a new, explicitly audited run"
            )
        if previous["status"] == "complete":
            if file_hash(output / "best.pt") != previous["best_sha256"]:
                raise ValueError("Completed checkpoint hash mismatch")
            print(f"Verified completed {output.name}", flush=True)
            return previous
    data = load_data(dataset)
    bank = TemporalInputs(data, config, device)
    model = TemporalModel(
        config, bank.n_assets, data.values.shape[1] - bank.n_assets, bank.n_updates
    ).to(device)
    teacher = make_teacher(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    rng = np.random.default_rng(seed)
    epoch, cursor, step, best_epoch = 0, 0, 0, 0
    order = rng.permutation(bank.fit_ids)
    best_score, elapsed = float("inf"), 0.0
    metadata = previous or {
        "identity": identity,
        "config": config,
        "device": device,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "started_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "status": "running",
        "fit_origins": len(bank.fit_ids),
        "selection_origins": len(data.split_ids("selection")),
        "calibration_scored": False,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "precision": "float32",
        "scheduler": None,
        "amp_scaler": None,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    write_json(manifest_file, metadata)
    if previous:
        checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        if checkpoint["identity"] != identity:
            raise ValueError("Checkpoint identity mismatch")
        model.load_state_dict(checkpoint["model"])
        teacher.load_state_dict(checkpoint["teacher"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and key != "step":
                    state[key] = value.to(device)
        rng.bit_generator.state = checkpoint["numpy_rng"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if device == "mps" and checkpoint["device_rng"] is not None:
            torch.mps.set_rng_state(checkpoint["device_rng"])
        if device.startswith("cuda") and checkpoint["device_rng"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["device_rng"])
        epoch, cursor, step = checkpoint["epoch"], checkpoint["cursor"], checkpoint["step"]
        order = checkpoint["order"]
        best_score, best_epoch, elapsed = (
            checkpoint[k] for k in ("best_score", "best_epoch", "elapsed")
        )
    started = time.monotonic()

    def best_payload() -> dict:
        return {
            "identity": identity,
            "config": config,
            "model": cpu_state(model),
            "normalization": bank.state(),
            "epoch": best_epoch,
            "selection_score": best_score,
        }

    def checkpoint_now() -> None:
        device_rng = None
        if device == "mps":
            device_rng = torch.mps.get_rng_state()
        elif device.startswith("cuda"):
            device_rng = torch.cuda.get_rng_state_all()
        save_checkpoint(
            output / "last.pt",
            {
                "identity": identity,
                "model": cpu_state(model),
                "teacher": cpu_state(teacher),
                "optimizer": optimizer.state_dict(),
                "numpy_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "device_rng": device_rng,
                "epoch": epoch,
                "cursor": cursor,
                "step": step,
                "order": order,
                "best_score": best_score,
                "best_epoch": best_epoch,
                "elapsed": elapsed + time.monotonic() - started,
                "normalization": bank.state(),
            },
        )

    if not previous:
        best_score = selection_score(model, bank, arm, config["batch_size"])
        save_checkpoint(output / "best.pt", best_payload())
        checkpoint_now()
    initial_steps = step
    # A checkpoint can land exactly at an epoch boundary, before its validation pass.
    gradient, parts = None, {}
    while epoch < config["epochs"]:
        model.train()
        while cursor < len(order):
            ids = order[cursor : cursor + config["batch_size"]]
            batch = bank.batch(ids, future=arm in {"C", "D"})
            optimizer.zero_grad(set_to_none=True)
            loss, parts = training_loss(model, teacher, batch, arm, config)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}")
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config["gradient_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            if arm in {"C", "D"}:
                update_teacher(teacher, model, config["ema_decay"])
            cursor += len(ids)
            step += 1
            if step % config["checkpoint_every_steps"] == 0:
                checkpoint_now()
            if stop_after_steps is not None and step - initial_steps >= stop_after_steps:
                checkpoint_now()
                metadata.update(
                    status="checkpointed",
                    steps=step,
                    completed_epochs=epoch,
                    best_epoch=best_epoch,
                    best_selection=best_score,
                )
                write_json(manifest_file, metadata)
                return metadata
        epoch += 1
        cursor = 0
        if epoch % config["selection_every_epochs"] == 0 or epoch == config["epochs"]:
            score = selection_score(model, bank, arm, config["batch_size"])
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite selection score")
            if score < best_score:
                best_score, best_epoch = score, epoch
                save_checkpoint(output / "best.pt", best_payload())
            row = {
                "epoch": epoch,
                "step": step,
                "selection": score,
                "best_selection": best_score,
                "gradient_norm": None if gradient is None else float(gradient.detach().cpu()),
                **{k: float(v.cpu()) for k, v in parts.items()},
            }
            with (output / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            print(
                f"{output.name} epoch {epoch}/{config['epochs']}: "
                f"selection={score:.6f}, best={best_score:.6f} (epoch {best_epoch})",
                flush=True,
            )
        order = rng.permutation(bank.fit_ids)
        checkpoint_now()
    sync(device)
    metadata.update(
        status="complete",
        steps=step,
        completed_epochs=epoch,
        best_epoch=best_epoch,
        best_selection=best_score,
        elapsed_seconds=elapsed + time.monotonic() - started,
        max_rss_platform_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        rss_units="bytes" if platform.system() == "Darwin" else "KiB",
        best_sha256=file_hash(output / "best.pt"),
        completed_at_utc=pd.Timestamp.now(tz="UTC").isoformat(),
    )
    write_json(manifest_file, metadata)
    return metadata


@torch.no_grad()
def predict(
    model: TemporalModel, bank: TemporalInputs, ids: np.ndarray, batch_size: int, *, revised: bool
) -> tuple[dict[str, NormalForecast], np.ndarray]:
    model.eval()
    fields = ["initial"] + (["revised"] if revised else [])
    means = {name: [] for name in fields}
    sigmas = {name: [] for name in fields}
    states = []
    for offset in range(0, len(ids), batch_size):
        batch = bank.batch(ids[offset : offset + batch_size])
        out = model(batch, revised=revised)
        states.append(out["state"].cpu().numpy())
        for name in fields:
            means[name].append(out[name + "_mean"].cpu().numpy() * bank.target_scale)
            sigmas[name].append(out[name + "_sigma"].cpu().numpy() * bank.target_scale)
    return {
        name: NormalForecast(np.concatenate(means[name]), np.concatenate(sigmas[name]))
        for name in fields
    }, np.concatenate(states)


def evaluate(
    dataset: Path, run: Path, *, device: str = "cpu", allow_exploratory: bool = False
) -> dict:
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Evaluation requires a completed selection run")
    if file_hash(run / "best.pt") != manifest["best_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if (
        _identity(config, dataset, manifest["identity"]["arm"], manifest["identity"]["seed"])
        != checkpoint["identity"]
    ):
        raise ValueError("Evaluation code/data identity differs from the selected checkpoint")
    data = load_data(dataset)
    bank = TemporalInputs(data, config, device)
    model = TemporalModel(
        config, bank.n_assets, data.values.shape[1] - bank.n_assets, bank.n_updates
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    ids = data.split_ids("selection")
    if allow_exploratory:
        ids = np.concatenate([ids, data.split_ids("diagnostic")])
    arm = manifest["identity"]["arm"]
    forecasts, states = predict(model, bank, ids, config["batch_size"], revised=arm in {"B", "D"})
    fit = data.split_ids("fit")
    correlation, _ = fit_correlations(
        data.targets[fit], bank.risk_numpy[fit], data.config["baseline"]["factor_rank"]
    )
    names, weights = query_bank(bank.n_assets, data.config["baseline"]["seed"])
    risk = bank.risk_numpy[:, 0]
    thresholds = np.quantile(risk[fit], [0.5, 0.9])
    output = run / ("evaluation_exploratory" if allow_exploratory else "evaluation_selection")
    output.mkdir(exist_ok=True)
    summaries = []
    for mode, forecast in forecasts.items():
        scores, frame, queries, groups = _metrics(
            data, ids, forecast, bank.target_scale, correlation, names, weights, risk, thresholds
        )
        for label, content in (
            ("scores", scores),
            ("forecasts", frame),
            ("queries", queries),
            ("regimes", groups),
        ):
            content.to_parquet(output / f"{mode}_{label}.parquet", index=False)
        for split, group in scores.groupby("split"):
            summaries.append(
                {
                    "mode": mode,
                    "split": split,
                    "pinball": float(group.pinball.mean()),
                    "coverage_10_90": float(group.coverage_10_90.mean()),
                    "normalized_mse": float(group.normalized_mse.mean()),
                }
            )
    centered = states - states.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered.reshape(-1, config["width"]), compute_uv=False)
    probabilities = singular**2 / np.maximum((singular**2).sum(), 1e-12)
    rank = float(np.exp(-(probabilities * np.log(np.maximum(probabilities, 1e-12))).sum()))
    result = {
        "checkpoint_sha256": manifest["best_sha256"],
        "identity": checkpoint["identity"],
        "best_epoch": manifest["best_epoch"],
        "ewma_fallback_selected": manifest["best_epoch"] == 0,
        "scores": summaries,
        "date_centered_effective_rank": rank,
        "effective_rank_role": "diagnostic, not predictive skill or number of economic factors",
        "calibration_scored": False,
        "allow_exploratory": allow_exploratory,
    }
    write_json(output / "summary.json", result)
    return result
