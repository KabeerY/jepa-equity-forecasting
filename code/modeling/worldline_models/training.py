from __future__ import annotations

import json
import platform
import random
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from worldline_models.config import resolve_path
from worldline_models.data import (
    DateGroupedBatchSampler,
    EventBalancedBatchSampler,
    FeatureDataset,
    FeatureStore,
    TickerBalancedBatchSampler,
)
from worldline_models.diagnostics import cross_sectional_latent_health, latent_health
from worldline_models.masking import FinanceMasker
from worldline_models.models import representation_model_from_config
from worldline_models.probes import representation_probes


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return device


def _model(config: dict[str, Any], dataset: FeatureDataset) -> torch.nn.Module:
    return representation_model_from_config(config, dataset.ontology)


def _dataset(
    store: FeatureStore,
    config: dict[str, Any],
    role: str,
) -> FeatureDataset:
    data = config["data"]
    domain = "stock" if config["module"] == "m1" else "context"
    return FeatureDataset(
        store,
        domain,
        split=data[f"{role}_split"],
        start=data.get(f"{role}_start"),
        end=data.get(f"{role}_end"),
    )


def _loaders(
    train: FeatureDataset,
    validation: FeatureDataset,
    config: dict[str, Any],
) -> tuple[DataLoader, DataLoader]:
    training = config["training"]
    batch_size = int(training["batch_size"])
    workers = int(training.get("workers", 0))
    if config["module"] == "m1":
        date_grouped = training.get("batching", "ticker_balanced") == "date_grouped"
        if date_grouped:
            dates_per_batch = int(training.get("dates_per_batch", 8))
            batch_sampler = DateGroupedBatchSampler(
                train.date_codes,
                (~train.missing).any(axis=1),
                batch_size=batch_size,
                dates_per_batch=dates_per_batch,
                seed=int(training["seed"]),
                samples_per_epoch=training.get("samples_per_epoch"),
            )
        else:
            batch_sampler = TickerBalancedBatchSampler(
                train.ticker_codes,
                batch_size=batch_size,
                seed=int(training["seed"]),
                samples_per_epoch=training.get("samples_per_epoch"),
            )
        train_loader = DataLoader(
            train,
            batch_sampler=batch_sampler,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
        )
        if date_grouped:
            validation_batch_sampler = DateGroupedBatchSampler(
                validation.date_codes,
                (~validation.missing).any(axis=1),
                batch_size=batch_size,
                dates_per_batch=int(training.get("dates_per_batch", 8)),
                seed=int(training["seed"]) + 99_999,
                samples_per_epoch=min(
                    len(validation), batch_size * int(training["validation_batches"])
                ),
                reshuffle_each_epoch=False,
            )
        else:
            validation_batch_sampler = TickerBalancedBatchSampler(
                validation.ticker_codes,
                batch_size=batch_size,
                seed=int(training["seed"]) + 99_999,
                samples_per_epoch=min(
                    len(validation), batch_size * int(training["validation_batches"])
                ),
                reshuffle_each_epoch=False,
            )
        validation_loader = DataLoader(
            validation,
            batch_sampler=validation_batch_sampler,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
        )
    else:
        event_index = train.ontology.feature_index("event_present")
        event_rows = train.values[:, event_index] > 0
        batch_sampler = EventBalancedBatchSampler(
            event_rows,
            batch_size=batch_size,
            event_fraction=float(training.get("event_batch_fraction", 0.25)),
            seed=int(training["seed"]),
            samples_per_epoch=int(training.get("samples_per_epoch") or len(train)),
        )
        train_loader = DataLoader(
            train,
            batch_sampler=batch_sampler,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
        )
    if config["module"] != "m1":
        validation_loader = DataLoader(
            validation,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
        )
    return train_loader, validation_loader


def _masker(dataset: FeatureDataset, config: dict[str, Any], seed_offset: int = 0) -> FinanceMasker:
    masking = config["masking"]
    recipes = tuple(masking["recipes"])
    if dataset.domain == "context" and "slow_state" not in recipes:
        recipes = (*recipes, "slow_state")
    return FinanceMasker(
        dataset.ontology,
        random_min=float(masking["random_min"]),
        random_max=float(masking["random_max"]),
        recipes=recipes,
        seed=int(config["training"]["seed"]) + seed_offset,
    )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str))
    temporary.replace(path)


def _require_finite(tensor: torch.Tensor, *, name: str, step: int | None = None) -> None:
    if torch.isfinite(tensor).all():
        return
    location = f" at step {step}" if step is not None else ""
    raise FloatingPointError(
        f"non-finite {name}{location}; stop this run before writing an invalid checkpoint"
    )


def _forward_model(
    model: torch.nn.Module,
    dataset: FeatureDataset,
    values: torch.Tensor,
    missing: torch.Tensor,
    first_mask: torch.Tensor,
    second_mask: torch.Tensor,
    row_indices: torch.Tensor,
) -> dict[str, torch.Tensor]:
    if dataset.domain != "stock":
        return model(values, missing, first_mask, second_mask)
    date_codes = torch.from_numpy(dataset.date_codes[row_indices.numpy()]).to(
        values.device, non_blocking=True
    )
    return model(
        values,
        missing,
        first_mask,
        second_mask,
        group_ids=date_codes,
    )


def _checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    config: dict[str, Any],
    store: FeatureStore,
    epoch: int,
    step: int,
    best_validation: float,
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "format_version": 1,
            "module": config["module"],
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "step": step,
            "best_validation": best_validation,
            "config": {key: value for key, value in config.items() if not key.startswith("_")},
            "feature_store": store.fingerprint(),
            "metrics": metrics,
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "platform": platform.platform(),
            },
        },
        temporary,
    )
    temporary.replace(path)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    masker: FinanceMasker,
    device: torch.device,
    *,
    max_batches: int,
    dataset: FeatureDataset,
    probe_config: dict[str, Any],
) -> dict[str, Any]:
    model.eval()
    totals: dict[str, list[float]] = defaultdict(list)
    recipe_losses: dict[str, list[float]] = defaultdict(list)
    latent_chunks: list[torch.Tensor] = []
    row_chunks: list[torch.Tensor] = []
    for batch_index, (values, missing, row_indices) in enumerate(loader):
        if batch_index >= max_batches:
            break
        values = values.to(device, non_blocking=True)
        missing = missing.to(device, non_blocking=True).bool()
        first = masker.make(values, missing)
        second = masker.make(values, missing)
        output = _forward_model(
            model,
            dataset,
            values,
            missing,
            first.artificial_mask,
            second.artificial_mask,
            row_indices,
        )
        _require_finite(output["loss"], name="validation loss")
        for key in (
            "loss",
            "prediction_loss",
            "token_loss",
            "value_loss",
            "view_loss",
            "regularizer_loss",
            "variance_loss",
            "covariance_loss",
            "shape_loss",
            "center_loss",
        ):
            if key in output:
                totals[key].append(float(output[key].detach().cpu()))
        recipe_losses[first.recipe].append(float(output["prediction_loss"].detach().cpu()))
        if sum(len(chunk) for chunk in latent_chunks) < 8192:
            encoded = model.encode(values, missing)
            if isinstance(encoded, tuple):
                encoded = encoded[0]
            latent_chunks.append(encoded.detach().cpu())
            row_chunks.append(row_indices.detach().cpu())
    metrics = {f"validation_{key}": float(np.mean(values)) for key, values in totals.items()}
    metrics["mask_family_losses"] = {
        key: float(np.mean(values)) for key, values in sorted(recipe_losses.items())
    }
    if latent_chunks:
        probe_latents = torch.cat(latent_chunks)[:8192]
        probe_rows = torch.cat(row_chunks)[:8192].numpy()
        metrics["latent_health"] = latent_health(probe_latents)
        if dataset.domain == "stock":
            metrics["cross_sectional_health"] = cross_sectional_latent_health(
                probe_latents,
                dataset.dates[probe_rows],
            )
        if probe_config.get("enabled", True):
            metrics["representation_probes"] = representation_probes(
                probe_latents.numpy(),
                probe_rows,
                dataset,
                horizon=int(probe_config.get("horizon_sessions", 5)),
                train_end=probe_config["train_end"],
            )
    model.train()
    return metrics


def _selection_score(
    metrics: dict[str, Any],
    config: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    score = float(metrics["validation_prediction_loss"])
    probe_metrics = metrics.get("representation_probes", {})
    future_probe_mean = float(probe_metrics.get("mean_r2", float("nan")))
    if np.isfinite(future_probe_mean):
        future_weight = float(
            config["probes"].get(
                "future_selection_weight",
                config["probes"].get("selection_weight", 0.02),
            )
        )
        score -= future_weight * float(np.clip(future_probe_mean, -1.0, 1.0))
    current_probe_mean = float(
        probe_metrics.get("current_state", {}).get("mean_r2", float("nan"))
    )
    if np.isfinite(current_probe_mean):
        score -= float(config["probes"].get("current_state_selection_weight", 0.0)) * float(
            np.clip(current_probe_mean, -1.0, 1.0)
        )

    objective = config.get("objective", {}).get("kind", "latent_token_v1")
    if config["module"] != "m1" or objective != "value_anchored_v2":
        health = metrics.get("latent_health", {})
        rank_fraction = float(health.get("effective_rank_fraction", 0.0))
        score += 10.0 * max(0.0, 0.25 - rank_fraction)
        return score, {"healthy": True, "violations": []}

    selection = config.get("selection", {})
    health = metrics.get("latent_health", {})
    cross = metrics.get("cross_sectional_health", {})
    checks = {
        "effective_rank": (
            float(health.get("effective_rank", 0.0)),
            float(selection.get("minimum_effective_rank", 8.0)),
            "minimum",
        ),
        "mean_absolute_correlation": (
            float(health.get("mean_absolute_off_diagonal_correlation", 1.0)),
            float(selection.get("maximum_mean_absolute_correlation", 0.60)),
            "maximum",
        ),
        "residual_effective_rank": (
            float(cross.get("residual_effective_rank", 0.0)),
            float(selection.get("minimum_residual_effective_rank", 6.0)),
            "minimum",
        ),
        "within_date_variance_share": (
            float(cross.get("within_date_variance_share", 0.0)),
            float(selection.get("minimum_within_date_variance_share", 0.10)),
            "minimum",
        ),
    }
    violations: list[dict[str, float | str]] = []
    penalty = 0.0
    for name, (value, threshold, direction) in checks.items():
        failed = value < threshold if direction == "minimum" else value > threshold
        if failed:
            violations.append(
                {
                    "metric": name,
                    "value": value,
                    "threshold": threshold,
                    "direction": direction,
                }
            )
            scale = max(abs(threshold), 1e-6)
            penalty += abs(value - threshold) / scale
    healthy = not violations
    if not healthy:
        # Any healthy candidate beats every collapsed candidate. The continuous
        # penalty still ranks failed runs for debugging without declaring a winner.
        score += 100.0 + penalty
    return score, {"healthy": healthy, "violations": violations, "checks": checks}


def train_experiment(
    config: dict[str, Any],
    *,
    project_root: str | Path,
    output_dir: str | Path | None = None,
    resume: str | Path | None = None,
) -> dict[str, Any]:
    config = deepcopy(config)
    root = Path(project_root).expanduser().resolve()
    store = FeatureStore.open(resolve_path(root, config["data"]["feature_store"]))
    training = config["training"]
    seed_everything(int(training["seed"]))
    torch.set_float32_matmul_precision("high")
    device = select_device(training.get("device", "auto"))
    train_data = _dataset(store, config, "train")
    validation_data = _dataset(store, config, "validation")
    train_loader, validation_loader = _loaders(train_data, validation_data, config)
    model = _model(config, train_data).to(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    max_steps = int(training.get("max_steps") or (int(training["epochs"]) * len(train_loader)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps)
    amp_enabled = bool(training.get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled,
        init_scale=float(training.get("amp_init_scale", 4096.0)),
        growth_interval=int(training.get("amp_growth_interval", 4000)),
    )
    train_masker = _masker(train_data, config)
    validation_masker = _masker(validation_data, config, seed_offset=10_000)
    destination = (
        Path(output_dir or resolve_path(root, training["output_dir"])).expanduser().resolve()
    )
    destination.mkdir(parents=True, exist_ok=True)
    metrics_path = destination / "metrics.jsonl"
    step = 0
    start_epoch = 0
    best_validation = float("inf")
    resumed_from: str | None = None
    if resume:
        resume_path = Path(resume).expanduser().resolve()
        state = torch.load(resume_path, map_location=device, weights_only=False)
        if state["feature_store"] != store.fingerprint():
            raise ValueError("checkpoint feature-store fingerprint does not match")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        if amp_enabled:
            scaler.set_growth_interval(int(training.get("amp_growth_interval", 4000)))
        step = int(state["step"])
        start_epoch = int(state["epoch"])
        best_validation = float(state["best_validation"])
        resumed_from = str(resume_path)
        sampler = train_loader.batch_sampler
        if hasattr(sampler, "epoch"):
            sampler.epoch = start_epoch

    started = time.perf_counter()
    last_evaluation: dict[str, Any] = {}
    stop = False
    stop_reason: str | None = None
    unhealthy_streak = 0
    amp_overflow_skips = 0
    consecutive_amp_overflows = 0
    maximum_consecutive_amp_overflows = int(
        training.get("maximum_consecutive_amp_overflows", 8)
    )
    maximum_total_amp_overflows = int(training.get("maximum_total_amp_overflows", 64))
    for epoch in range(start_epoch, int(training["epochs"]) + 1):
        model.train()
        for values, missing, row_indices in train_loader:
            if step >= max_steps:
                stop = True
                break
            values = values.to(device, non_blocking=True)
            missing = missing.to(device, non_blocking=True).bool()
            first = train_masker.make(values, missing)
            second = train_masker.make(values, missing)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                output = _forward_model(
                    model,
                    train_data,
                    values,
                    missing,
                    first.artificial_mask,
                    second.artificial_mask,
                    row_indices,
                )
            _require_finite(output["loss"], name="training loss", step=step + 1)
            scaler.scale(output["loss"]).backward()
            scaler.unscale_(optimizer)
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                parameters, float(training["gradient_clip"])
            )
            if not bool(torch.isfinite(gradient_norm)):
                if not amp_enabled:
                    _require_finite(gradient_norm, name="gradient norm", step=step + 1)
                scale_before = float(scaler.get_scale())
                # unscale_ has already recorded the non-finite gradients.
                # GradScaler.step therefore skips the optimizer mutation, and
                # update lowers the scale for the next independent batch.
                scaler.step(optimizer)
                scaler.update()
                amp_overflow_skips += 1
                consecutive_amp_overflows += 1
                overflow_record = {
                    "kind": "amp_overflow_skip",
                    "attempted_step": step + 1,
                    "epoch": epoch,
                    "scale_before": scale_before,
                    "scale_after": float(scaler.get_scale()),
                    "consecutive_skips": consecutive_amp_overflows,
                    "total_skips": amp_overflow_skips,
                    "elapsed_seconds": time.perf_counter() - started,
                }
                with metrics_path.open("a") as handle:
                    handle.write(json.dumps(overflow_record) + "\n")
                print(json.dumps(overflow_record), flush=True)
                if (
                    consecutive_amp_overflows > maximum_consecutive_amp_overflows
                    or amp_overflow_skips > maximum_total_amp_overflows
                ):
                    raise FloatingPointError(
                        "AMP gradient overflow budget exhausted before a safe optimizer step"
                    )
                continue
            consecutive_amp_overflows = 0
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            model.update_target()
            step += 1

            if step % int(training["log_every_steps"]) == 0:
                record = {
                    "kind": "train",
                    "step": step,
                    "epoch": epoch,
                    "recipe": first.recipe,
                    "learning_rate": scheduler.get_last_lr()[0],
                    "elapsed_seconds": time.perf_counter() - started,
                }
                for key in (
                    "loss",
                    "prediction_loss",
                    "token_loss",
                    "value_loss",
                    "view_loss",
                    "regularizer_loss",
                    "variance_loss",
                    "covariance_loss",
                    "shape_loss",
                    "center_loss",
                ):
                    if key in output:
                        record[key] = float(output[key].detach().cpu())
                with metrics_path.open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)

            should_evaluate = step % int(training["evaluate_every_steps"]) == 0
            if should_evaluate or step == max_steps:
                last_evaluation = evaluate(
                    model,
                    validation_loader,
                    validation_masker,
                    device,
                    max_batches=int(training["validation_batches"]),
                    dataset=validation_data,
                    probe_config=config["probes"],
                )
                last_evaluation.update({"kind": "validation", "step": step, "epoch": epoch})
                selection_score, selection_health = _selection_score(last_evaluation, config)
                last_evaluation["selection_score"] = selection_score
                last_evaluation["selection_health"] = selection_health
                with metrics_path.open("a") as handle:
                    handle.write(json.dumps(last_evaluation) + "\n")
                print(json.dumps(last_evaluation), flush=True)
                healthy = bool(selection_health["healthy"])
                unhealthy_streak = 0 if healthy else unhealthy_streak + 1
                if healthy and selection_score < best_validation:
                    best_validation = selection_score
                    _checkpoint(
                        destination / "best.pt",
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        config=config,
                        store=store,
                        epoch=epoch,
                        step=step,
                        best_validation=best_validation,
                        metrics=last_evaluation,
                    )
                patience = int(training.get("collapse_patience_evaluations", 0))
                grace = int(training.get("collapse_grace_steps", max_steps + 1))
                if patience and step >= grace and unhealthy_streak >= patience:
                    stop = True
                    stop_reason = (
                        f"latent-health gates failed for {unhealthy_streak} consecutive evaluations"
                    )
            if step % int(training["checkpoint_every_steps"]) == 0:
                _checkpoint(
                    destination / "latest.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    config=config,
                    store=store,
                    epoch=epoch,
                    step=step,
                    best_validation=best_validation,
                    metrics=last_evaluation,
                )
            if stop:
                break
        if stop:
            break

    if not last_evaluation:
        last_evaluation = evaluate(
            model,
            validation_loader,
            validation_masker,
            device,
            max_batches=int(training["validation_batches"]),
            dataset=validation_data,
            probe_config=config["probes"],
        )
        selection_score, selection_health = _selection_score(last_evaluation, config)
        last_evaluation["selection_score"] = selection_score
        last_evaluation["selection_health"] = selection_health
    _checkpoint(
        destination / "final.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        config=config,
        store=store,
        epoch=epoch,
        step=step,
        best_validation=best_validation,
        metrics=last_evaluation,
    )
    result = {
        "module": config["module"],
        "regularizer": config["regularization"]["kind"],
        "device": str(device),
        "steps": step,
        "stop_reason": stop_reason,
        "elapsed_seconds": time.perf_counter() - started,
        "resumed_from": resumed_from,
        "amp_overflow_skips": amp_overflow_skips,
        "output_dir": str(destination),
        "feature_store": store.fingerprint(),
        **last_evaluation,
    }
    _write_json(destination / "run_manifest.json", result)
    return result


def screen_regularizers(
    config: dict[str, Any],
    *,
    project_root: str | Path,
    output_dir: str | Path,
    full_after_screen: bool = False,
    resume_full_if_available: bool = False,
) -> dict[str, Any]:
    screening = config["screening"]
    screen_root = Path(output_dir).expanduser().resolve()
    screen_root.mkdir(parents=True, exist_ok=True)
    summary_path = screen_root / "screening_summary.json"

    def selected_full_config(winner: str) -> dict[str, Any]:
        full = deepcopy(config)
        full["regularization"]["kind"] = winner
        full["regularization"]["weight"] = float(
            screening.get("candidate_weights", {}).get(
                winner, full["regularization"]["weight"]
            )
        )
        for key, value in screening.get("candidate_overrides", {}).get(winner, {}).items():
            full["regularization"][key] = value
        full["training"]["max_steps"] = None
        return full

    if resume_full_if_available and summary_path.exists():
        summary = json.loads(summary_path.read_text())
        winner = summary.get("winner")
        if summary.get("full_run") is not None or not winner or not full_after_screen:
            return summary
        full_output = screen_root / f"full_{winner}"
        latest = full_output / "latest.pt"
        resume_path = latest if latest.exists() else None
        summary["resume_requested"] = True
        summary["resumed_from"] = str(resume_path) if resume_path else None
        summary["full_run"] = train_experiment(
            selected_full_config(str(winner)),
            project_root=project_root,
            output_dir=full_output,
            resume=resume_path,
        )
        _write_json(summary_path, summary)
        return summary

    results: list[dict[str, Any]] = []
    for kind in screening["candidates"]:
        candidate = deepcopy(config)
        candidate["regularization"]["kind"] = kind
        candidate["regularization"]["weight"] = float(
            screening.get("candidate_weights", {}).get(kind, candidate["regularization"]["weight"])
        )
        for key, value in screening.get("candidate_overrides", {}).get(kind, {}).items():
            candidate["regularization"][key] = value
        candidate["training"]["max_steps"] = int(screening["max_steps"])
        candidate["training"]["epochs"] = 999
        candidate["training"]["evaluate_every_steps"] = int(screening["max_steps"])
        candidate["data"]["train_end"] = screening["fit_end"]
        candidate["data"]["validation_split"] = "train"
        candidate["data"]["validation_start"] = screening["diagnostic_start"]
        candidate["data"]["validation_end"] = screening["diagnostic_end"]
        candidate["probes"]["train_end"] = screening["probe_train_end"]
        result = train_experiment(
            candidate,
            project_root=project_root,
            output_dir=screen_root / f"screen_{kind}",
        )
        results.append(result)
    healthy_results = [
        item for item in results if bool(item.get("selection_health", {}).get("healthy", False))
    ]
    winner = (
        min(healthy_results, key=lambda item: float(item["selection_score"]))["regularizer"]
        if healthy_results
        else None
    )
    summary: dict[str, Any] = {
        "status": "winner_selected" if winner else "no_healthy_candidate",
        "winner": winner,
        "candidates": results,
    }
    _write_json(summary_path, summary)
    if full_after_screen and winner:
        summary["full_run"] = train_experiment(
            selected_full_config(winner),
            project_root=project_root,
            output_dir=screen_root / f"full_{winner}",
        )
        _write_json(summary_path, summary)
    elif full_after_screen:
        summary["full_run"] = None
        summary["message"] = (
            "No candidate cleared the predeclared latent-health gates; full training was not run."
        )
        _write_json(summary_path, summary)
    return summary
