"""Frozen-estimator repair, separate calibration/test draws, no neural updates."""

from __future__ import annotations

import time

import numpy as np

from response_function_v2.controls import obs, obs_mask
from response_function_v2.evaluate import load_model
from response_function_v2.model import blocked_support
from response_function_v2.train import load_data

from .common import BASE, CONFIG, PROJECT, RUN, read, save, setup, sha, utc
from .draws import draw, parameters
from .estimator import Estimator, LegacyEstimator, comparison, intervals


def records(out, truth, radii):
    error = (out["prediction"] - truth) ** 2
    supported = out["supported"]
    count = supported.sum((0, 1))
    values = []
    for radius in radii:
        lower, upper = intervals(out, radius)
        hit = (truth >= lower) & (truth <= upper)
        width = upper - lower
        interval_score = (
            width
            + 10 * np.maximum(lower - truth, 0)
            + 10 * np.maximum(truth - upper, 0)
        )
        values.append(
            {
                "radius": radius,
                "mse": error.mean((0, 1)),
                "coverage80_all": hit.mean((0, 1)),
                "coverage80_supported": (hit & supported).sum((0, 1))
                / np.maximum(count, 1),
                "width_supported": (width * supported).sum((0, 1))
                / np.maximum(count, 1),
                "interval_score_all": interval_score.mean((0, 1)),
                "support_fraction": supported.mean((0, 1)),
                "functions": len(truth),
                "reported_variance": out["variance"].mean((0, 1)),
                "outcome_noise": out["outcome_noise"].mean(0),
            }
        )
    return values


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [max(0, center - half), min(1, center + half)]


def point_validation(est, data, penalty, debias):
    support = blocked_support(data["f"].shape[1]).numpy()
    result = est.estimate(data, penalty, debias, queries=data["f"][:, ~support])
    target = obs(data["y"][:, ~support])
    mask = obs_mask(data["mask"][:, ~support])
    per_coordinate = ((result["prediction"] - target) ** 2 * mask).sum(
        (0, 1)
    ) / np.maximum(mask.sum((0, 1)), 1)
    return float(per_coordinate.mean()), per_coordinate


def calibrate(est, penalty, debias, cfg, seed):
    base = {s: [] for s in cfg["sensitivity_radii"]}
    robust = {s: [] for s in cfg["sensitivity_radii"]}
    for fi, family in enumerate(cfg["calibration_families"]):
        theta = parameters(seed + fi, cfg["calibration_functions_per_family"])
        left, _ = draw(seed + 100 + fi, theta, 60, family)
        left = est.estimate(left, penalty, debias)
        statistics = {s: [] for s in cfg["sensitivity_radii"]}
        for wi, world in enumerate(cfg["null_worlds"]):
            right, _ = draw(seed + 200 + fi * 20 + wi, theta, 60, family, world)
            right = est.estimate(right, penalty, debias)
            for radius in cfg["sensitivity_radii"]:
                value, eligible, _ = comparison(left, right, radius)
                statistics[radius].append(np.where(eligible, value, np.nan))
                if world == "base":
                    base[radius].append(value[eligible])
        for radius in cfg["sensitivity_radii"]:
            maximum = np.nanmax(np.stack(statistics[radius]), axis=0)
            robust[radius].append(maximum[np.isfinite(maximum)])

    def threshold(parts):
        values = np.concatenate(parts)
        return float(np.quantile(values, 0.95)) if len(values) else None

    return {
        str(radius): {
            "base": threshold(base[radius]),
            "nuisance_max": threshold(robust[radius]),
        }
        for radius in cfg["sensitivity_radii"]
    }


def evaluate_estimator(est, penalty, debias, cfg, seed, thresholds, full_grid=True):
    scores = []
    monitor = []
    lengths = cfg["lengths"] if full_grid else [60]
    for li, length in enumerate(lengths):
        for fi, family in enumerate(cfg["test_families"]):
            theta = parameters(
                seed + fi * 100 + length, cfg["test_functions_per_family"]
            )
            left, _ = draw(seed + 1000 + fi * 100 + length, theta, length, family)
            before = est.estimate(left, penalty, debias) if length == 60 else None
            for wi, world in enumerate(
                cfg["null_worlds"] + cfg["stress_worlds"] + ["mechanism_change"]
            ):
                data, truth = draw(
                    seed + 2000 + fi * 100 + wi * 3 + length,
                    theta,
                    length,
                    family,
                    "base" if world == "mechanism_change" else world,
                    est.queries,
                    world == "mechanism_change",
                )
                result = est.estimate(data, penalty, debias)
                for score in records(
                    result, truth["query_mean"], cfg["sensitivity_radii"]
                ):
                    scores.append(
                        {"length": length, "family": family, "world": world, **score}
                    )
                if length != 60:
                    continue
                for radius in cfg["sensitivity_radii"]:
                    statistic, eligible, support = comparison(before, result, radius)
                    for rule, threshold in thresholds[str(radius)].items():
                        if threshold is None:
                            eligible = np.zeros_like(eligible)
                            alerts = eligible
                        else:
                            alerts = (statistic > threshold) & eligible
                        count = int(alerts.sum())
                        total = len(alerts)
                        monitor.append(
                            {
                                "radius": radius,
                                "family": family,
                                "world": world,
                                "rule": rule,
                                "alerts": count,
                                "functions": total,
                                "fraction": count / total,
                                "wilson95": wilson(count, total),
                                "eligible_fraction": float(eligible.mean()),
                                "supported_query_fraction": float(support.mean()),
                            }
                        )
    return scores, monitor


def repeated_sampling(est, penalty, debias, cfg):
    rows = []
    for fi, family in enumerate(("interaction", "sinusoidal")):
        theta = parameters(cfg["repeated_sampling_seed"] + fi, cfg["repeat_functions"])
        expanded = np.repeat(theta, cfg["repeats_per_function"], axis=0)
        for wi, world in enumerate(("base", "correlation_shift")):
            data, truth = draw(
                cfg["repeated_sampling_seed"] + 100 + fi * 10 + wi,
                expanded,
                60,
                family,
                world,
                est.queries,
            )
            result = est.estimate(data, penalty, debias)
            oracle = est.estimate(
                data, penalty, debias, oracle_features=truth["support_mean"]
            )
            shape = (
                cfg["repeat_functions"],
                cfg["repeats_per_function"],
                len(est.queries),
                4,
            )
            p = result["prediction"].reshape(shape)
            truth = truth["query_mean"].reshape(shape)[:, 0]
            variance = p.var(1)
            bias = (p.mean(1) - truth) ** 2
            mse = ((p - truth[:, None]) ** 2).mean(1)
            np.testing.assert_allclose(mse, bias + variance, atol=1e-10, rtol=1e-10)
            rows.append(
                {
                    "family": family,
                    "world": world,
                    "functions": len(theta),
                    "replicates": cfg["repeats_per_function"],
                    "mse": mse.mean((0, 1)),
                    "bias_squared": bias.mean((0, 1)),
                    "bias_squared_mc_corrected": (
                        bias - p.var(1, ddof=1) / cfg["repeats_per_function"]
                    ).mean((0, 1)),
                    "sampling_variance": variance.mean((0, 1)),
                    "reported_variance": result["variance"].mean((0, 1)),
                    "privileged_noiseless_estimation_mse": (
                        (
                            oracle["prediction"]
                            - truth.repeat(cfg["repeats_per_function"], axis=0)
                        )
                        ** 2
                    ).mean((0, 1)),
                    "oracle_used_by_feasible_fit": False,
                }
            )
    return rows


def summarize_gate(scores, monitor, cfg):
    rows = [
        r
        for r in scores
        if r["length"] == 60
        and r["world"] in cfg["null_worlds"]
        and r["radius"] == cfg["default_sensitivity_radius"]
    ]
    alerts = [
        r
        for r in monitor
        if r["rule"] == "nuisance_max"
        and r["radius"] == cfg["default_sensitivity_radius"]
    ]
    signed = all(
        r["coverage80_supported"][0] >= cfg["mean_coverage_min"]
        and r["support_fraction"][0] >= cfg["support_min"]
        and r["width_supported"][0] <= cfg["interval_width_caps"][0]
        for r in rows
    )
    full = all(
        np.all(np.asarray(r["coverage80_supported"]) >= cfg["mean_coverage_min"])
        and np.all(np.asarray(r["width_supported"]) <= cfg["interval_width_caps"])
        for r in rows
        if r["world"] not in ("missing_activity", "missing_returns")
    )
    null_ok = all(
        r["fraction"] <= cfg["single_comparison_false_alert_max"]
        for r in alerts
        if r["world"] in cfg["null_worlds"]
    )
    power_ok = all(
        r["fraction"] >= cfg["single_comparison_power_min"]
        for r in alerts
        if r["world"] == "mechanism_change"
    )
    remote = [
        r
        for r in scores
        if r["length"] == 60
        and r["world"] == "out_of_support"
        and r["radius"] == cfg["default_sensitivity_radius"]
    ]
    remote_ok = all(
        r["support_fraction"][0] <= cfg["remote_support_max"] for r in remote
    )
    return {
        "signed_mean_inference_screen": signed,
        "full_observable_screen": full,
        "single_comparison_null_screen": null_ok,
        "large_change_power_screen": power_ok,
        "remote_support_screen": remote_ok,
        "signed_qualification": signed and null_ok and power_ok and remote_ok,
        "full_target_qualification": signed
        and full
        and null_ok
        and power_ok
        and remote_ok,
    }


def main():
    setup()
    cfg = read(CONFIG)
    directory = RUN / "stage_a"
    directory.mkdir(exist_ok=True)
    assert not (directory / "complete.json").exists(), (
        "Never overwrite an executed repair stage"
    )
    source = [
        __file__,
        PROJECT / "code/research/response_function_v3/geometry.py",
        PROJECT / "code/research/response_function_v3/estimator.py",
        PROJECT / "code/research/response_function_v3/draws.py",
        CONFIG,
        PROJECT / "docs/proposals/2026-11-15-response-function-repair/PROTOCOL.md",
    ]
    save(
        directory / "contract.json",
        {
            "at_utc": utc(),
            "sources": {
                str(__import__("pathlib").Path(p).relative_to(PROJECT)): sha(p)
                for p in source
            },
            "parent_manifest_sha256": sha(BASE / "final_manifest.json"),
            "test_results_opened_before_freeze": False,
            "neural_updates": 0,
        },
    )
    reference = load_data("synthetic_reference")
    financial_reference = load_data("financial_reference")
    validation = load_data("financial_validation_60")
    summaries = []
    started = time.monotonic()
    entries = []
    for parent in sorted((BASE / "coders").glob("b*_*")):
        for phase in ("synthetic", "financial"):
            model, state = load_model(parent, phase)
            entries.append((parent.name + "_" + phase, model, "NEURAL", state["step"]))
            entries.append(
                ("LEGACY_" + parent.name + "_" + phase, model, "LEGACY", state["step"])
            )
    entries.extend((name, None, name, 0) for name in ("QUADRATIC", "KERNEL32"))
    for name, model, kind, step in entries:
        estimate = (
            LegacyEstimator(reference, model)
            if kind == "LEGACY"
            else Estimator(reference, model, kind, cfg["rank_relative_tolerance"])
        )
        finance = (
            LegacyEstimator(financial_reference, model)
            if kind == "LEGACY"
            else Estimator(
                financial_reference, model, kind, cfg["rank_relative_tolerance"]
            )
        )
        practical = []
        for debias in (False,) if kind == "LEGACY" else (False, True):
            for penalty in cfg["penalties"]:
                error, coordinate = point_validation(
                    finance, validation, penalty, debias
                )
                practical.append(
                    {
                        "penalty": penalty,
                        "debias": debias,
                        "observed_validation_mse": error,
                        "coordinate_mse": coordinate,
                    }
                )
        choice = min(practical, key=lambda r: r["observed_validation_mse"])
        save(
            directory / f"{name}_selection.json",
            {
                "candidates": practical,
                "choice": choice,
                "test_selects_nothing": True,
                "selected_step": step,
                "rank": estimate.rank,
            },
        )
        for debias in (False,) if kind == "LEGACY" else (False, True):
            for penalty in cfg["penalties"]:
                identity = f"{name}_p{penalty}_" + ("debias" if debias else "ridge")
                thresholds = calibrate(
                    estimate, penalty, debias, cfg, cfg["calibration_seed_stage_a"]
                )
                scores, monitor = evaluate_estimator(
                    estimate, penalty, debias, cfg, cfg["test_seed_stage_a"], thresholds
                )
                gate = summarize_gate(scores, monitor, cfg)
                repeats = (
                    repeated_sampling(estimate, penalty, debias, cfg)
                    if name.startswith("b16_")
                    else []
                )
                save(
                    directory / f"{identity}.json",
                    {
                        "name": name,
                        "penalty": penalty,
                        "debias": debias,
                        "scope": "fixed-global-basis/prior, finite-class radius sensitivity; not a financial coverage guarantee",
                        "thresholds": thresholds,
                        "scores": scores,
                        "monitor": monitor,
                        "repeated_sampling": repeats,
                        "gate": gate,
                    },
                )
                summaries.append(
                    {
                        "name": name,
                        "penalty": penalty,
                        "debias": debias,
                        "practical": choice["penalty"] == penalty
                        and choice["debias"] == debias,
                        **gate,
                    }
                )
        save(directory / "summary.json", summaries)
        print(
            {"stage_a_scored": name, "seconds": time.monotonic() - started}, flush=True
        )
    stage_b = any(
        not r["full_target_qualification"]
        for r in summaries
        if r["name"].startswith("b16_")
        and r["name"].endswith("financial")
        and r["practical"]
    )
    save(
        directory / "complete.json",
        {
            "status": "complete",
            "at_utc": utc(),
            "seconds": time.monotonic() - started,
            "models": len(entries),
            "estimator_configurations": len(summaries),
            "neural_updates": 0,
            "adaptation_stage_needed": stage_b,
            "historical_student_campaign_started": False,
        },
    )
    print(read(directory / "complete.json"), flush=True)


if __name__ == "__main__":
    main()
