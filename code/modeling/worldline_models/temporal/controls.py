from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from worldline_models.revision.baselines import (
    NormalForecast,
    TrainScaler,
    fit_correlations,
    summary_histories,
)
from worldline_models.revision.data import file_hash, load_data, write_json
from worldline_models.revision.experiment import _metrics
from worldline_models.revision.metrics import query_bank

from .inputs import TemporalInputs
from .network import GaussianHead, RevisionHead, TemporalModel, observable_loss
from .training import code_hash, cpu_state, predict, save_checkpoint, seed_all


class FrozenRevision(nn.Module):
    """Identical head capacity with an optional rescue view of original causal history."""

    def __init__(self, config: dict, summary_width: int, rescue: bool):
        super().__init__()
        self.rescue = rescue
        self.history = nn.Sequential(nn.Linear(summary_width, config["width"]), nn.GELU())
        self.revision = RevisionHead(config)
        self.head = GaussianHead(config)

    def forward(self, state, update, risk, history):
        # In the state-only control the same parameters receive a zeroed rescue view.
        history = history if self.rescue else torch.zeros_like(history)
        state = state + self.history(history)[:, None]
        return self.head(self.revision(state, update), risk)


def repair(
    dataset: Path,
    run: Path,
    *,
    rescue: bool = False,
    allow_exploratory: bool = False,
    resume: bool = False,
) -> dict:
    metadata = json.loads((run / "manifest.json").read_text())
    if metadata["identity"]["data_manifest_sha256"] != file_hash(dataset / "manifest.json"):
        raise ValueError("Head repair dataset differs from the parent training dataset")
    if metadata["identity"]["code_sha256"] != code_hash():
        raise ValueError("Head repair requires the parent scientific code version")
    if metadata["status"] != "complete" or file_hash(run / "best.pt") != metadata["best_sha256"]:
        raise ValueError("Head repair requires the verified completed parent checkpoint")
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    identity = {
        "parent_sha256": metadata["best_sha256"],
        "code_sha256": code_hash(),
        "data_sha256": file_hash(dataset / "manifest.json"),
        "rescue": rescue,
        "allow_exploratory": allow_exploratory,
    }
    folder = run / ("history_rescue" if rescue else "head_repair")
    if folder.exists() and any(folder.iterdir()):
        if not resume:
            raise FileExistsError("Refusing to overwrite a head control without --resume")
        if (folder / "summary.json").exists():
            previous = json.loads((folder / "summary.json").read_text())
            if previous["identity"] != identity:
                raise ValueError("Head-control resume identity mismatch")
            if file_hash(folder / "best.pt") != previous["best_sha256"]:
                raise ValueError("Head checkpoint hash mismatch")
            return previous
    started = time.monotonic()
    seed_all(metadata["identity"]["seed"] + 500, config["cpu_threads"])
    data = load_data(dataset)
    bank = TemporalInputs(data, config)
    parent = TemporalModel(config)
    parent.load_state_dict(checkpoint["model"])
    parent.requires_grad_(False)
    fit, selection = data.split_ids("fit"), data.split_ids("selection")
    eval_ids = (
        np.concatenate([selection, data.split_ids("diagnostic")])
        if allow_exploratory
        else selection
    )
    encode_ids = np.concatenate([fit, eval_ids])
    _, latent = predict(parent, bank, encode_ids, config["batch_size"], revised=False)
    states = torch.zeros(len(data.origins), bank.n_assets, config["width"])
    states[encode_ids] = torch.from_numpy(latent)
    raw = summary_histories(data)
    scaler = TrainScaler().fit(raw[fit])
    summaries = torch.from_numpy(scaler.transform(raw))
    model = FrozenRevision(config, summaries.shape[1], rescue)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    rng = np.random.default_rng(metadata["identity"]["seed"] + 500)

    def forecasts(ids):
        return model(states[ids], bank.updates[ids], bank.risk[ids], summaries[ids])

    @torch.no_grad()
    def score():
        mean, sigma = forecasts(selection)
        return float(observable_loss(mean, sigma, bank.target[selection]))

    best, best_epoch, best_weights = score(), 0, cpu_state(model)
    for epoch in range(1, config["repair_epochs"] + 1):
        order = rng.permutation(fit)
        for offset in range(0, len(order), config["batch_size"]):
            ids = order[offset : offset + config["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            mean, sigma = forecasts(ids)
            loss = observable_loss(mean, sigma, bank.target[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config["gradient_clip"], error_if_nonfinite=True
            )
            optimizer.step()
        current = score()
        if not np.isfinite(current):
            raise FloatingPointError("Head-control score is not finite")
        if current < best:
            best, best_epoch, best_weights = current, epoch, cpu_state(model)
    model.load_state_dict(best_weights)
    with torch.no_grad():
        mean, sigma = forecasts(eval_ids)
    forecast = NormalForecast(mean.numpy() * bank.target_scale, sigma.numpy() * bank.target_scale)
    correlation, _ = fit_correlations(data.targets[fit], bank.risk_numpy[fit], 2)
    names, weights = query_bank(bank.n_assets, data.config["baseline"]["seed"])
    risk = bank.risk_numpy[:, 0]
    scores, frame, queries, groups = _metrics(
        data,
        eval_ids,
        forecast,
        bank.target_scale,
        correlation,
        names,
        weights,
        risk,
        np.quantile(risk[fit], [0.5, 0.9]),
    )
    folder.mkdir(exist_ok=True)
    save_checkpoint(
        folder / "best.pt",
        {
            "identity": identity,
            "model": best_weights,
            "summary_scaler": scaler,
            "config": config,
            "normalization": bank.state(),
            "epoch": best_epoch,
        },
    )
    for name, content in (
        ("scores", scores),
        ("forecasts", frame),
        ("queries", queries),
        ("regimes", groups),
    ):
        content.to_parquet(folder / f"{name}.parquet", index=False)
    result = {
        "identity": identity,
        "best_epoch": best_epoch,
        "best_selection": best,
        "best_sha256": file_hash(folder / "best.pt"),
        "calibration_scored": False,
        "parent_encoder_frozen": True,
        "elapsed_seconds": time.monotonic() - started,
        "rescue_view": "full pre-cutoff history summaries" if rescue else "zeros",
        "partial_resume": "restart this small deterministic head fit; parent never retrained",
        "scores": [
            {
                "split": split,
                "pinball": float(group.pinball.mean()),
                "coverage_10_90": float(group.coverage_10_90.mean()),
            }
            for split, group in scores.groupby("split")
        ],
    }
    write_json(folder / "summary.json", result)
    print(
        f"{run.name} {folder.name}: best={best:.6f}, epoch={best_epoch}, "
        f"{result['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return result
