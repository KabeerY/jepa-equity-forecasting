"""Paired function/seed and calendar/seed sensitivities; no new fitting choices."""

from __future__ import annotations

import numpy as np

from response_function_v2.train import load_data

from .common import CONFIG, RUN, read, save, setup
from .draws import draw, parameters
from .estimator import Estimator
from .evaluate_b import load_parent


def financial(variant, reference):
    directory = RUN / "stage_b_evaluation"
    alternatives = []
    baselines = []
    for seed in (151151, 151152):
        arrays = []
        for kind in (variant, reference):
            selection = read(directory / f"{kind}_{seed}_selection.json")["choice"]
            path = (
                directory
                / f"{kind}_{seed}_p{selection['penalty']}_{'debias' if selection['debias'] else 'ridge'}_financial.npz"
            )
            with np.load(path) as d:
                issue = d["issue"]
                loss = d["episode_loss"]
                dates = np.unique(issue)
                arrays.append(np.array([loss[issue == day].mean() for day in dates]))
        alternatives.append(arrays[0])
        baselines.append(arrays[1])
    a, b = np.asarray(alternatives), np.asarray(baselines)
    blocks = [np.flatnonzero(dates // 60 == j) for j in np.unique(dates // 60)]
    rng = np.random.default_rng(159151)
    gains = []
    for _ in range(5000):
        seeds = rng.integers(2, size=2)
        indices = np.concatenate(
            [blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]
        )
        gains.append(
            100 * (1 - a[seeds][:, indices].mean() / b[seeds][:, indices].mean())
        )
    return {
        "gain_percent": 100 * (1 - a.mean() / b.mean()),
        "seed_calendar_percentile95": np.quantile(gains, [0.025, 0.975]),
        "dates": len(dates),
        "blocks": len(blocks),
        "seeds": 2,
    }


def synthetic():
    cfg = read(CONFIG)
    reference = load_data("synthetic_reference")
    losses = {}
    for variant in ("FROZEN", "FINANCIAL", "REHEARSAL", "EXTRA_FINANCIAL"):
        seed_losses = []
        for seed in cfg["seeds"]:
            model, _ = load_parent(RUN / f"stage_b/{variant}_{seed}")
            est = Estimator(reference, model)
            families = []
            for fi, family in enumerate(cfg["test_families"]):
                theta = parameters(
                    cfg["test_seed_stage_b"] + fi * 100 + 60,
                    cfg["test_functions_per_family"],
                )
                worlds = []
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
                        est.queries,
                    )
                    out = est.estimate(data, 1.0, False)
                    worlds.append(
                        ((out["prediction"] - truth["query_mean"]) ** 2).mean(1)
                    )
                families.append(np.mean(worlds, axis=0))
            seed_losses.append(np.stack(families))
        losses[variant] = np.stack(seed_losses)
    results = {}
    for baseline in ("FROZEN", "FINANCIAL", "EXTRA_FINANCIAL"):
        for target in ("signed_mean", "all_four"):
            a = (
                losses["REHEARSAL"][..., 0]
                if target == "signed_mean"
                else losses["REHEARSAL"].mean(-1)
            )
            b = (
                losses[baseline][..., 0]
                if target == "signed_mean"
                else losses[baseline].mean(-1)
            )
            rng = np.random.default_rng(159152)
            gains = []
            for _ in range(5000):
                seeds = rng.integers(2, size=2)
                ids = rng.integers(a.shape[-1], size=(a.shape[1], a.shape[-1]))
                aa = np.stack([a[seeds, j][:, ids[j]] for j in range(a.shape[1])])
                bb = np.stack([b[seeds, j][:, ids[j]] for j in range(b.shape[1])])
                gains.append(100 * (1 - aa.mean() / bb.mean()))
            results[f"REHEARSAL_vs_{baseline}_{target}"] = {
                "gain_percent": 100 * (1 - a.mean() / b.mean()),
                "paired_seed_function_percentile95": np.quantile(gains, [0.025, 0.975]),
                "scope": "conditional on three declared function families/four environments; two seeds, no financial confirmation",
            }
    return results


def main():
    setup()
    result = {
        "financial": {
            baseline: financial("REHEARSAL", baseline)
            for baseline in ("FROZEN", "FINANCIAL", "EXTRA_FINANCIAL")
        },
        "synthetic": synthetic(),
        "optimizer_updates": 0,
        "scope": "exploratory paired sensitivities, not multiplicity-adjusted",
    }
    save(RUN / "paired_sensitivities.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
