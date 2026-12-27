"""Retain ordinary regression controls; point scores do not certify inference."""

from __future__ import annotations

import numpy as np

from response_function_v2.controls import predict, obs, obs_mask
from response_function_v2.model import blocked_support
from response_function_v2.train import load_data

from .common import CONFIG, RUN, read, save, setup, sha
from .draws import draw, parameters


def predictions(data, ref, method, penalty, common=False):
    support = blocked_support(60).numpy()
    return np.stack(
        [
            predict(
                data["f"][i, support],
                data["y"][i, support],
                data["mask"][i, support],
                ref["queries"] if common else data["f"][i, ~support],
                method,
                ref,
                penalty,
            )
            for i in range(len(data["f"]))
        ]
    )


def mse(prediction, data):
    query = ~blocked_support(60).numpy()
    mask = obs_mask(data["mask"][:, query])
    target = obs(data["y"][:, query])
    coordinate = ((prediction - target) ** 2 * mask).sum((0, 1)) / np.maximum(
        mask.sum((0, 1)), 1
    )
    return float(coordinate.mean()), coordinate


def main():
    setup()
    cfg = read(CONFIG)
    financial = load_data("financial_validation_60")
    audit = load_data("financial_audit_60")
    ref = load_data("financial_reference")
    sref = load_data("synthetic_reference")
    results = []
    for method in ("POOLED", "QUADRATIC", "KERNEL", "RANDOM16", "TREE"):
        choices = []
        for penalty in (1.0,) if method in ("POOLED", "TREE") else cfg["penalties"]:
            value, _ = mse(predictions(financial, ref, method, penalty), financial)
            choices.append({"penalty": penalty, "observed_validation_mse": value})
        chosen = min(choices, key=lambda r: r["observed_validation_mse"])["penalty"]
        predicted = predictions(audit, ref, method, chosen)
        query = ~blocked_support(60).numpy()
        mask = obs_mask(audit["mask"][:, query])
        target = obs(audit["y"][:, query])
        count = mask.sum(1)
        episode = np.nanmean(
            np.divide(
                ((predicted - target) ** 2 * mask).sum(1),
                count,
                out=np.full(count.shape, np.nan),
                where=count > 0,
            ),
            axis=1,
        )
        dates = np.unique(audit["issue"])
        score = float(np.mean([episode[audit["issue"] == d].mean() for d in dates]))
        rows = []
        for fi, family in enumerate(cfg["test_families"]):
            theta = parameters(
                cfg["test_seed_stage_b"] + fi * 100 + 60,
                cfg["test_functions_per_family"],
            )
            for wi, world in enumerate(cfg["null_worlds"]):
                if world not in (
                    "base",
                    "volatility_shift",
                    "correlation_shift",
                    "serial_dependence",
                ):
                    continue
                data, truth = draw(
                    cfg["test_seed_stage_b"] + 2000 + fi * 100 + wi * 3 + 60,
                    theta,
                    60,
                    family,
                    world,
                    sref["queries"],
                )
                p = predictions(data, sref, method, chosen, True)
                rows.append(
                    {
                        "family": family,
                        "world": world,
                        "mean_function_mse": ((p - truth["query_mean"]) ** 2).mean(
                            (0, 1)
                        ),
                    }
                )
        results.append(
            {
                "method": method,
                "selected_penalty": chosen,
                "selection": choices,
                "financial_equal_date_mse": score,
                "synthetic_mean_function_mse": np.mean(
                    [r["mean_function_mse"] for r in rows], 0
                ),
                "synthetic_slices": rows,
                "conditional_mean_inference_qualification": "not assessed for these ordinary point-only controls",
            }
        )
    save(
        RUN / "ordinary_point_controls.json",
        {
            "source_sha256": sha(__file__),
            "results": results,
            "scope": "Retained v2 controls, parameters selected on observed validation only. Supplementary point comparison after main test inspection, no test-driven selection or promotion. KERNEL is exact RBF ridge, distinct from the reference-function KERNEL32 inference arm.",
            "optimizer_updates": 0,
        },
    )
    print({"ordinary_point_controls": len(results), "optimizer_updates": 0})


if __name__ == "__main__":
    main()
