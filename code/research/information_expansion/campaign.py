"""Bounded representation comparison. Default describes the reviewable plan only."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from .common import PROJECT, RUN, clean, sha
from .controls import read_samples, ridge_target, normalized_targets
from .dataset import TARGETS, View
from .model import MatchedModel, tensor_history
from .profile import batches, gradient_norm, make_batch, norm_targets


def output_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(clean(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def validate(spec):
    assert spec["cells"] == ["SUP-C", "JEPA-C", "SUP-R", "JEPA-R", "FIXED-C", "FIXED-R"]
    assert spec["steps"] == 2000 and spec["scored_issuers_per_step"] == 8
    assert spec["width"] == 64 and spec["pool_max_issuers"] == 32
    assert spec["checkpoint_steps"] == [500, 1000, 1500, 2000]
    assert len(spec["seeds"]) == 5 and len(set(spec["seeds"])) == 5
    for pop in ("broad", "benchmark"):
        for fold in ("fit", "select", "calibrate", "development"):
            path = RUN / pop / f"{fold}_samples.npz"
            assert sha(path) == spec["sample_sha256"][f"{pop}/{fold}_samples.npz"]
    assert (
        spec["benchmark_transfer"]
        == "disabled; broad fit stops 2018, so it cannot issue 2017 forecasts"
    )
    assert spec["risk"] == "fixed shared issue-only EWMA residual risk"
    assert not spec["marginal_forecast_claim"] and not spec["identity_change_claim"]


def predict(model, view, data, mode):
    predictions = np.full_like(data["targets"], np.nan)
    states = np.zeros((len(predictions), 64), np.float32)
    model.eval()
    with torch.no_grad():
        for issue in np.unique(data["issue"]):
            rows = np.flatnonzero(data["issue"] == issue)
            for ids in np.array_split(rows, max(1, int(np.ceil(len(rows) / 128)))):
                h = tensor_history(view.history(int(issue), mode, data["asset"][ids]))
                result = model.serve(h)
                states[ids] = result["state"].numpy()
                predictions[ids] = result["observable"].numpy()
    return predictions, states


def selection_loss(model, view, data, mode, center, scale):
    pred, _ = predict(model, view, data, mode)
    truth = (data["targets"] - center) / scale
    valid = np.isfinite(truth)
    weights = np.array([1 / 12, 1 / 12, 1 / 12, 0.25, 0.25, 1 / 12, 1 / 12, 1 / 12])
    rows = view.fit[data["asset"]] & view.canonical[data["asset"]]
    losses = np.where(valid, (pred - np.nan_to_num(truth)) ** 2, 0) * weights
    scores = []
    for date in np.unique(data["issue"][rows]):
        take = rows & (data["issue"] == date)
        scores.append(losses[take].sum() / max((valid[take] * weights).sum(), 1e-12))
    return float(np.mean(scores))


def repair_head(states, samples, view, destination, penalties):
    """Same fit/selection dates and channels in every cell; no heldout tuning."""
    fit, val = samples["fit"], samples["select"]
    fm = view.fit[fit["asset"]] & view.canonical[fit["asset"]]
    vm = view.fit[val["asset"]] & view.canonical[val["asset"]]
    mean = states["fit"][fm].mean(0)
    std = np.maximum(states["fit"][fm].std(0), 1e-5)
    design = {
        fold: np.c_[np.ones(len(v)), ((v - mean) / std).clip(-10, 10)]
        for fold, v in states.items()
    }
    y = normalized_targets(fit)[fm]
    center, scale = np.nanmean(y, 0), np.nanstd(y, 0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1)
    choices, coefficients = {}, {}
    predictions = {f: np.full_like(d["targets"], np.nan) for f, d in samples.items()}
    for k, name in enumerate(TARGETS):
        result = ridge_target(
            design["fit"][fm],
            (y[:, k] - center[k]) / scale[k],
            fit["issue"][fm],
            design["select"][vm],
            (normalized_targets(val)[vm, k] - center[k]) / scale[k],
            val["issue"][vm],
            penalties,
        )
        if result is None:
            continue
        _, alpha, coef = result
        choices[name], coefficients[name] = alpha, coef
        for fold, data in samples.items():
            predictions[fold][:, k] = (design[fold] @ coef) * scale[k] + center[k]
            if k >= 5:
                predictions[fold][:, k] += np.nan_to_num(data["beta"][:, k - 5])
    output_json(
        destination / "head_repair.json",
        {
            "input_mean": mean,
            "input_scale": std,
            "target_mean": center,
            "target_scale": scale,
            "penalties": choices,
            "coefficients": coefficients,
            "heldout_tuning": False,
        },
    )
    for fold, p in predictions.items():
        np.savez_compressed(destination / f"{fold}_head_repair.npz", observable=p)


def execute(spec, config_path):
    if not spec["execution_authorized"]:
        raise ValueError(
            "Preparation freezes execution off. A separately reviewed campaign configuration is required."
        )
    validate(spec)
    torch.set_num_threads(1)
    destination = PROJECT / spec["output"]
    destination.mkdir(exist_ok=False, parents=True)
    output_json(
        destination / "execution_contract.json",
        {"config": spec, "config_sha256": sha(config_path)},
    )
    view = View("broad")
    view.normalization = json.loads((view.path / "normalization.json").read_text())
    samples = {fold: read_samples("broad", fold) for fold in view.folds}
    fit, selection = samples["fit"], samples["select"]
    center, scale = norm_targets(view, fit)
    started = time.monotonic()
    for seed in spec["seeds"]:
        schedule = batches(view, fit, spec["steps"], seed=seed)
        torch.manual_seed(seed)
        initial = MatchedModel(spec["width"])
        for cell in spec["cells"]:
            path = destination / f"{cell}_{seed}"
            path.mkdir()
            mode = cell[-1]
            auxiliary = (
                "jepa"
                if cell.startswith("JEPA")
                else "fixed"
                if cell.startswith("FIXED")
                else "none"
            )
            model = copy.deepcopy(initial)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=spec["learning_rate"],
                weight_decay=spec["weight_decay"],
            )
            weight, best, records = 0.0, None, []
            for step, sample in enumerate(schedule):
                if time.monotonic() - started > spec["wall_time_limit_seconds"]:
                    raise TimeoutError(
                        "Fixed campaign wall-time budget reached; no further workers launched."
                    )
                model.train()
                batch = make_batch(view, fit, sample, mode, center, scale, "cpu")
                optimizer.zero_grad(set_to_none=True)
                if step == 20 and auxiliary != "none":
                    _, stats = model.training_loss(*batch, auxiliary=auxiliary)
                    parameters = list(model.encoder.parameters())
                    obs, aux = (
                        gradient_norm(stats["observable_loss"], parameters),
                        gradient_norm(stats["latent_loss"], parameters),
                    )
                    if not torch.isfinite(aux) or aux <= 1e-10:
                        raise ValueError("Degenerate fit-only auxiliary gradient")
                    weight = min(1.0, 0.25 * obs.item() / aux.item())
                loss, stats = model.training_loss(
                    *batch, auxiliary=auxiliary, aux_weight=weight
                )
                if not torch.isfinite(loss):
                    raise ValueError(
                        "Nonfinite candidate loss; stop instead of retuning"
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                model.after_step(stats)
                if step + 1 in spec["checkpoint_steps"]:
                    score = selection_loss(model, view, selection, mode, center, scale)
                    records.append(
                        {
                            "step": step + 1,
                            "fit_loss": loss.detach().item(),
                            "selection_loss": score,
                        }
                    )
                    if best is None or score < best[0]:
                        best = (score, step + 1, copy.deepcopy(model.state_dict()))
            model.load_state_dict(best[2])
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "target_center": center,
                    "target_scale": scale,
                    "cell": cell,
                    "seed": seed,
                    "selected_step": best[1],
                },
                path / "selected.pt",
            )
            output_json(
                path / "learning_curve.json",
                {
                    "records": records,
                    "selected_step": best[1],
                    "auxiliary_weight": weight,
                    "schedule": schedule,
                    "config_sha256": sha(config_path),
                },
            )
            states = {}
            for fold, data in samples.items():
                pred, states[fold] = predict(model, view, data, mode)
                np.savez_compressed(
                    path / f"{fold}_outputs.npz",
                    observable=pred * scale + center,
                    state=states[fold],
                )
            repair_head(states, samples, view, path, spec["ridge_penalties"])
            output_json(
                path / "complete.json",
                {"steps": spec["steps"], "status": "complete", "workers_remaining": 0},
            )
    output_json(
        destination / "complete.json",
        {
            "status": "complete",
            "candidate_parents": 30,
            "updates": 60000,
            "financial_forecast_or_change_claim": False,
            "workers_remaining": 0,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT
        / "config/modeling/information_expansion_campaign_proposed_2026-11-14.json",
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    spec = json.loads(args.config.read_text())
    validate(spec)
    if args.execute:
        execute(spec, args.config)
    else:
        print(
            json.dumps(
                {
                    "status": "plan_validated_no_training",
                    "config": str(args.config),
                    "cells": spec["cells"],
                    "candidate_parents": 30,
                    "max_updates": 60000,
                    "execution_authorized": spec["execution_authorized"],
                    "new_updates": 0,
                }
            )
        )
