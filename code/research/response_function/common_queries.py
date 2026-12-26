"""Common-condition function errors and independent-window stability diagnostics."""

from __future__ import annotations

import time

import numpy as np
import torch
from scipy.stats import t as student_t

from .common import CONFIG, RUN, read, save, setup, sha, utc
from .evaluate import METHODS, control_predictions, load_model, neural_predictions
from .model import blocked_support, tensor_batch
from .synthetic import TRAIN_FAMILIES, UNSEEN_FAMILIES, episodes, law
from .train import load_data


def score(prediction, truth, stats=None, length=60):
    error = (prediction - truth) ** 2
    result = {
        "mean_mse": float(error.mean()),
        "coordinate_mean_mse": error.mean((0, 1)),
        "per_function_mse": error.mean((1, 2)),
    }
    if stats is not None:
        supported = stats["supported"]
        n = int(blocked_support(length).sum())
        interval = student_t.ppf(0.9, max(1, (n + 4) // 5 - 1)) * np.sqrt(
            stats["mean_variance"]
        )
        covered = np.abs(prediction - truth) <= interval
        result.update(
            {
                "mean_coverage80_supported": float(
                    (covered & supported).sum() / max(supported.sum(), 1)
                ),
                "mean_coverage80_all": float(covered.mean()),
                "supported_fraction": float(supported.mean()),
                "supported_mse": float(
                    (error * supported).sum() / max(supported.sum(), 1)
                ),
                "prior_fraction_mean": float(stats["prior_fraction"].mean()),
            }
        )
    return result


def independent_packet(seed, theta, length, family, world):
    rng = np.random.default_rng(seed)
    count = len(theta)
    f = rng.normal(size=(count, length, 3))
    if world == "volatility_shift":
        f *= np.array([1.8, 1.4, 1.2])
    elif world == "correlation_shift":
        f[..., 1] = 0.8 * f[..., 0] + 0.6 * f[..., 1]
    elif world == "weak_excitation":
        f *= 0.04
    mean, activity, sigma = law(f, theta, family)
    y = np.stack(
        (
            mean + sigma * rng.normal(size=mean.shape),
            activity + 0.3 * rng.normal(size=mean.shape),
        ),
        -1,
    )
    return {
        "f": f.astype("float32"),
        "y": y.astype("float32"),
        "mask": np.ones_like(y, bool),
    }


def discrepancy(a, b):
    # Signed conditional mean is separate from residual risk/activity changes.
    keep = a["supported"][..., 0] & b["supported"][..., 0]
    variance = a["mean_variance"][..., 0] + b["mean_variance"][..., 0] + 0.001
    squared = (a["prediction"][..., 0] - b["prediction"][..., 0]) ** 2 / variance
    support = keep.sum(1)
    value = (squared * keep).sum(1) / np.maximum(support, 1)
    return value, support >= 8, support / keep.shape[1]


def stability(model, reference, penalty, seed):
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, 0.45, (128, 6))
    a = independent_packet(seed + 1, theta, 60, "interaction", "base")
    b = independent_packet(seed + 2, theta, 60, "interaction", "base")
    left = neural_predictions(model, a, reference, penalty, "reference")
    right = neural_predictions(model, b, reference, penalty, "reference")
    values, valid, _ = discrepancy(left, right)
    threshold = float(np.quantile(values[valid], 0.95))
    result = {
        "threshold": threshold,
        "independent_calibration_functions": 128,
        "calibration_support_fraction": float(valid.mean()),
        "worlds": [],
        "scope": "single comparison, independent observations; not annual M6 calibration",
    }
    for fi, family in enumerate(("interaction", "sinusoidal")):
        theta = rng.normal(0, 0.45, (64, 6))
        left = neural_predictions(
            model,
            independent_packet(seed + 10 + fi, theta, 60, family, "base"),
            reference,
            penalty,
            "reference",
        )
        for wi, world in enumerate(
            (
                "base",
                "volatility_shift",
                "correlation_shift",
                "weak_excitation",
                "mechanism_change",
            )
        ):
            changed = theta.copy()
            if world == "mechanism_change":
                changed[:, 1] += 0.8
            packet = independent_packet(
                seed + 20 + fi * 10 + wi, changed, 60, family, world
            )
            right = neural_predictions(model, packet, reference, penalty, "reference")
            value, eligible, coverage = discrepancy(left, right)
            alerts = (value > threshold) & eligible
            result["worlds"].append(
                {
                    "family": family,
                    "world": world,
                    "functions": 64,
                    "alerts": int(alerts.sum()),
                    "alert_fraction_all_functions": float(alerts.mean()),
                    "eligible_fraction": float(eligible.mean()),
                    "supported_queries": float(coverage.mean()),
                    "abstentions": int((~eligible).sum()),
                }
            )
    return result


def main():
    setup()
    directory = RUN / "common_queries"
    directory.mkdir(exist_ok=True)
    source = {
        "source_sha256": sha(__file__),
        "scope": "declared common-query and single-window diagnostics; no model selection or optimizer updates",
    }
    if (directory / "contract.json").exists():
        assert read(directory / "contract.json") == source
    else:
        save(directory / "contract.json", source)
    cfg = read(CONFIG)
    reference_np = load_data("synthetic_reference")
    reference = tensor_batch(reference_np)
    q = reference_np["queries"]
    penalties = read(RUN / "evaluation/synthetic_control_selection.json")["selected"]
    grids = []
    for fi, family in enumerate(TRAIN_FAMILIES + UNSEEN_FAMILIES):
        for li, length in enumerate(cfg["synthetic_lengths"]):
            for world in cfg["synthetic_worlds"]:
                data = episodes(
                    151115000 + fi * 100 + li,
                    cfg["synthetic_evaluation_episodes_per_cell"],
                    length,
                    family,
                    world,
                    queries=q,
                )
                grids.append((family, length, world, data))
    controls = []
    for family, length, world, data in grids:
        for method in METHODS:
            p = control_predictions(
                data, reference_np, method, penalties[method], "reference"
            )
            values = score(p, data["truth"])
            values.pop("per_function_mse")
            controls.append(
                {
                    "family": family,
                    "length": length,
                    "world": world,
                    "method": method,
                    **values,
                }
            )
    save(directory / "controls.json", controls)
    neural, nulls = [], {}
    started = time.monotonic()
    for parent in sorted((RUN / "coders").glob("b*_*")):
        nulls[parent.name] = {}
        for phase in ("synthetic", "financial"):
            model, _ = load_model(parent, phase)
            penalty = read(RUN / f"evaluation/{parent.name}_{phase}_selection.json")[
                "regularization"
            ]
            for family, length, world, data in grids:
                out = neural_predictions(model, data, reference, penalty, "reference")
                values = score(out["prediction"], data["truth"], out, length)
                values.pop("per_function_mse")
                neural.append(
                    {
                        "parent": parent.name,
                        "phase": phase,
                        "family": family,
                        "length": length,
                        "world": world,
                        **values,
                    }
                )
            nulls[parent.name][phase] = stability(model, reference, penalty, 15111900)
            save(directory / "neural.json", neural)
            save(directory / "stability.json", nulls)
            print(
                {
                    "common_queries_scored": parent.name,
                    "phase": phase,
                    "seconds": time.monotonic() - started,
                },
                flush=True,
            )
    # Exactly observationally equivalent hidden-driver worlds remain impossible
    # to adjudicate as company changes, independent of learned target quality.
    rng = np.random.default_rng(15111999)
    f, e, noise = rng.normal(size=(3, 4096))
    hidden = 0.7 * f + np.sqrt(1 - 0.7**2) * e
    first = f + 0.8 * hidden + 0.5 * noise
    second = 1.56 * f + 0.8 * np.sqrt(1 - 0.7**2) * e + 0.5 * noise
    assert np.allclose(first, second, atol=2e-14)
    save(
        directory / "complete.json",
        {
            "status": "complete",
            "at_utc": utc(),
            "common_queries": 32,
            "cases": len(grids),
            "checkpoint_scores": 8,
            "neural_optimizer_updates": 0,
            "hidden_driver_observational_equivalence_max_error": float(
                abs(first - second).max()
            ),
            "economic_identity_identifiable": False,
        },
    )


if __name__ == "__main__":
    main()
