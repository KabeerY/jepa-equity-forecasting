"""Newly frozen test draws after validation-only adaptation and budget decisions."""

from __future__ import annotations

import time

import numpy as np
import torch

from response_function_v2.model import FunctionCoder, blocked_support
from response_function_v2.train import load_data
from response_function_v2.controls import obs, obs_mask
from response_function_v2.evaluate import codec_health

from .common import CONFIG, PROJECT, RUN, read, save, setup, sha, utc
from .estimator import Estimator, LegacyEstimator
from .stage_a import calibrate, evaluate_estimator, point_validation, summarize_gate


def load_parent(folder):
    value = torch.load(folder / "selected.pt", weights_only=False, map_location="cpu")
    model = FunctionCoder(16)
    model.load_state_dict(value["ema"])
    model.eval()
    return model, value


def financial_score(est, data, penalty, debias):
    support = blocked_support(60).numpy()
    p = est.estimate(data, penalty, debias, queries=data["f"][:, ~support])[
        "prediction"
    ]
    y = obs(data["y"][:, ~support])
    mask = obs_mask(data["mask"][:, ~support])
    error = (p - y) ** 2
    count = mask.sum(1)
    coordinate = np.divide(
        (error * mask).sum(1), count, out=np.full(count.shape, np.nan), where=count > 0
    )
    per_episode = np.nanmean(coordinate, 1)
    dates = np.unique(data["issue"])
    return {
        "equal_date_mse": float(
            np.mean([per_episode[data["issue"] == d].mean() for d in dates])
        ),
        "coordinate_mse": np.nanmean(coordinate, 0),
        "episode_loss": per_episode,
        "issue": data["issue"],
        "asset": data["asset"],
    }


def main():
    setup()
    cfg = read(CONFIG)
    assert read(RUN / "stage_b/complete.json")["status"] == "complete"
    directory = RUN / "stage_b_evaluation"
    directory.mkdir(exist_ok=True)
    assert not (directory / "complete.json").exists()
    sources = [
        __file__,
        PROJECT / "code/research/response_function_v3/stage_a.py",
        PROJECT / "code/research/response_function_v3/estimator.py",
        PROJECT / "code/research/response_function_v3/draws.py",
        PROJECT / "code/research/response_function_v3/geometry.py",
        CONFIG,
    ]
    save(
        directory / "contract.json",
        {
            "at_utc": utc(),
            "sources": {
                str(__import__("pathlib").Path(p).relative_to(PROJECT)): sha(p)
                for p in sources
            },
            "checkpoints": {
                str(p.relative_to(PROJECT)): sha(p)
                for p in (RUN / "stage_b").glob("*/selected.pt")
            },
            "test_seed": cfg["test_seed_stage_b"],
            "calibration_seed": cfg["calibration_seed_stage_b"],
            "test_changes_no_selection_or_budget": True,
        },
    )
    ref = load_data("synthetic_reference")
    fref = load_data("financial_reference")
    validation = load_data("financial_validation_60")
    audit = load_data("financial_audit_60")
    entries = []
    for folder in sorted((RUN / "stage_b").glob("*_*")):
        if not folder.is_dir() or not (folder / "selected.pt").exists():
            continue
        model, state = load_parent(folder)
        entries.append((folder.name, model, "NEURAL", state["step"]))
        if folder.name.startswith("FROZEN_"):
            entries.append(("LEGACY_" + folder.name, model, "LEGACY", state["step"]))
    entries.extend((name, None, name, 0) for name in ("QUADRATIC", "KERNEL32"))
    summary = []
    started = time.monotonic()
    for name, model, kind, step in entries:
        estimator = (
            LegacyEstimator(ref, model)
            if kind == "LEGACY"
            else Estimator(ref, model, kind)
        )
        finance = (
            LegacyEstimator(fref, model)
            if kind == "LEGACY"
            else Estimator(fref, model, kind)
        )
        choices = []
        for debias in (False,) if kind == "LEGACY" else (False, True):
            for penalty in cfg["penalties"]:
                value, coordinate = point_validation(
                    finance, validation, penalty, debias
                )
                choices.append(
                    {
                        "penalty": penalty,
                        "debias": debias,
                        "observed_validation_mse": value,
                        "coordinate_mse": coordinate,
                    }
                )
        choice = min(choices, key=lambda r: r["observed_validation_mse"])
        save(
            directory / f"{name}_selection.json",
            {
                "choice": choice,
                "rows": choices,
                "selected_step": step,
                "source_model_selected_before_test": True,
                "codec_health": codec_health(model, validation)
                if model is not None
                else None,
            },
        )
        for option in choices:
            penalty, debias = option["penalty"], option["debias"]
            identity = f"{name}_p{penalty}_" + ("debias" if debias else "ridge")
            thresholds = calibrate(
                estimator, penalty, debias, cfg, cfg["calibration_seed_stage_b"]
            )
            scores, monitor = evaluate_estimator(
                estimator, penalty, debias, cfg, cfg["test_seed_stage_b"], thresholds
            )
            gate = summarize_gate(scores, monitor, cfg)
            fs = financial_score(finance, audit, penalty, debias)
            np.savez_compressed(
                directory / f"{identity}_financial.npz",
                **{k: fs.pop(k) for k in ("episode_loss", "issue", "asset")},
            )
            save(
                directory / f"{identity}.json",
                {
                    "name": name,
                    "penalty": penalty,
                    "debias": debias,
                    "practical": choice["penalty"] == penalty
                    and choice["debias"] == debias,
                    "scores": scores,
                    "monitor": monitor,
                    "thresholds": thresholds,
                    "gate": gate,
                    "financial_audit": fs,
                },
            )
            summary.append(
                {
                    "name": name,
                    "penalty": penalty,
                    "debias": debias,
                    "practical": choice["penalty"] == penalty
                    and choice["debias"] == debias,
                    "financial_audit": fs,
                    **gate,
                }
            )
        save(directory / "summary.json", summary)
        print(
            {"stage_b_scored": name, "seconds": time.monotonic() - started}, flush=True
        )
    save(
        directory / "complete.json",
        {
            "status": "complete",
            "at_utc": utc(),
            "seconds": time.monotonic() - started,
            "models": len(entries),
            "estimator_configurations": len(summary),
            "new_optimizer_updates": 0,
            "historical_student_updates": 0,
            "test_selected_nothing": True,
        },
    )
    print(read(directory / "complete.json"), flush=True)


if __name__ == "__main__":
    main()
