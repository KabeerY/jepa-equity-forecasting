"""Observed-outcome scores, honest chronological calibration and paired inference."""

from __future__ import annotations

import numpy as np
from scipy.stats import t as student_t

from behavior_completion.probability import score_rows, weighted_quantile
from information_expansion.controls import date_weights
from response_function_v2.controls import obs, obs_mask

from .common import CONFIG, RUN, read, save, setup, sha, utc
from .data import Dataset

HORIZONS = (1, 5, 20)


def stress_levels(data):
    issues, first = np.unique(data.data["issue"], return_index=True)
    f = np.asarray(data.data["f"][first], float)
    centered = f - f.mean(1, keepdims=True)
    covariance = np.einsum("nli,nlj->nij", centered, centered) / 59
    diagonal = np.diagonal(covariance, axis1=1, axis2=2)
    correlation = covariance / np.sqrt(
        diagonal[:, :, None] * diagonal[:, None, :]
    ).clip(1e-12)
    return issues, np.sqrt((f * f).mean((1, 2))), correlation


def stress_contract(datasets):
    _, excitation, correlation = stress_levels(datasets["fit"])
    reference = correlation.mean(0)
    distance = np.sqrt(((correlation - reference) ** 2).sum((1, 2)))
    save(
        RUN / "conditional_stress_contract.json",
        {
            "excitation95": float(np.quantile(excitation, 0.95)),
            "correlation_distance95": float(np.quantile(distance, 0.95)),
            "correlation_reference": reference,
            "fit_dates_only": True,
            "scope": "retrospective conditioning-market slices; never serving inputs",
        },
    )


def forecast_measures(y, mu, scale, df):
    values = score_rows(y, mu, scale, df)
    assert np.isfinite(mu).all() and np.isfinite(scale).all() and (scale > 0).all()
    return {
        key: np.where(np.isfinite(y), value, np.nan) for key, value in values.items()
    }


def daily(values, issues, take):
    good = take & np.isfinite(values)
    dates, inverse, count = np.unique(
        issues[good], return_inverse=True, return_counts=True
    )
    return dates, np.bincount(inverse, weights=values[good]) / count


def paired(a, b, dates, block=126, probability=0.975, draws=5000):
    assert a.shape == b.shape and a.shape[1] == len(dates)
    blocks = [np.flatnonzero(dates // block == k) for k in np.unique(dates // block)]
    rng = np.random.default_rng(151169)
    values = []
    for _ in range(draws):
        seeds = rng.integers(a.shape[0], size=a.shape[0])
        indices = np.concatenate(
            [blocks[k] for k in rng.integers(len(blocks), size=len(blocks))]
        )
        values.append(
            100 * (1 - a[seeds][:, indices].mean() / b[seeds][:, indices].mean())
        )
    tail = (1 - probability) / 2
    return {
        "gain_percent": float(100 * (1 - a.mean() / b.mean())),
        "interval_percent": np.quantile(values, [tail, 1 - tail]),
        "interval_probability": probability,
        "seeds": len(a),
        "dates": len(dates),
        "calendar_blocks": len(blocks),
        "block_sessions": block,
        "scope": "paired inspected-development seed/calendar sensitivity; few independent market blocks; approximate inference",
    }


def scales(forecast, data, df):
    rms = np.exp(np.clip(forecast[:, 3], np.log(1e-5), np.log(1.0)))
    return rms[:, None] * np.sqrt(HORIZONS) * np.sqrt((df - 2) / df)


def score_one(label, forecasts, conditional, datasets, df, store):
    view = datasets["fit"].view
    stress = read(RUN / "conditional_stress_contract.json")
    cal = datasets["calibrate"].data
    fit_cal = view.fit[cal["asset"]]
    scale_cal = scales(forecasts["calibrate"], cal, df)
    multiplier, calibration = [], []
    for k in range(3):
        good = fit_cal & np.isfinite(cal["targets"][:, k])
        ratio = (
            np.abs(cal["targets"][good, k] - forecasts["calibrate"][good, k])
            / scale_cal[good, k]
        )
        raw_multiplier = weighted_quantile(
            ratio, date_weights(cal["issue"][good]), 0.8
        ) / student_t.ppf(0.9, df)
        multiplier.append(float(np.clip(raw_multiplier, 0.1, 10)))
        calibration.append(
            {
                "rows": int(good.sum()),
                "multiplier": raw_multiplier,
                "fit_CIKs_only": True,
            }
        )
    output = {"calibration": calibration, "folds": {}}
    primary = {}
    for fold, data in datasets.items():
        raw = data.data
        issue = np.asarray(raw["issue"])
        year = np.array([x[:4] for x in view.sessions[issue]])
        stress_dates, excitation, correlations = stress_levels(data)
        distance = np.sqrt(
            ((correlations - stress["correlation_reference"]) ** 2).sum((1, 2))
        )
        excitation_mask = np.isin(
            issue, stress_dates[excitation > stress["excitation95"]]
        )
        correlation_mask = np.isin(
            issue, stress_dates[distance > stress["correlation_distance95"]]
        )
        scale = scales(forecasts[fold], raw, df)
        output["folds"][fold] = {}
        groups = {g: view.split[raw["asset"]] == g for g in np.unique(view.split)}
        groups["all"] = np.ones(len(issue), bool)
        per_crps, cached = [], {}
        for k, h in enumerate(HORIZONS):
            metrics = forecast_measures(
                raw["targets"][:, k], forecasts[fold][:, k], scale[:, k], df
            )
            cached[k, "raw"] = metrics
            cached[k, "calibrated"] = forecast_measures(
                raw["targets"][:, k],
                forecasts[fold][:, k],
                scale[:, k] * multiplier[k],
                df,
            )
            per_crps.append(metrics["crps"] / (raw["ewma_rms"] * np.sqrt(h)))
        crps_composite = np.nanmean(np.stack(per_crps, -1), -1)
        for group, take in groups.items():
            entry = {"rows": int(take.sum()), "years": {}}
            if not take.any():
                continue
            slices = {
                "all": take,
                **{str(y): take & (year == y) for y in np.unique(year)},
                "high_market_excitation": take & excitation_mask,
                "changed_driver_correlation": take & correlation_mask,
            }
            for label_year, subset in slices.items():
                if not subset.any():
                    continue
                values = {"forecast": {}}
                if conditional is not None:
                    loss = conditional[fold]
                    values["conditional_mse_four"] = [
                        float(daily(loss[:, k], issue, subset)[1].mean())
                        for k in range(4)
                    ]
                    values["conditional_mse_composite"] = float(
                        daily(np.nanmean(loss, 1), issue, subset)[1].mean()
                    )
                for k, h in enumerate(HORIZONS):
                    forecasts_out = {}
                    for calibration_name, factor in (
                        ("raw", 1.0),
                        ("calibrated", multiplier[k]),
                    ):
                        measures = cached[k, calibration_name]
                        scores = {
                            metric: float(daily(value, issue, subset)[1].mean())
                            for metric, value in measures.items()
                        }
                        scores["point_rmse"] = float(np.sqrt(scores["point_mse"]))
                        forecasts_out[calibration_name] = scores
                    values["forecast"][str(h)] = forecasts_out
                entry["years"][label_year] = values
            output["folds"][fold][group] = entry
        if fold == "development":
            allowed = view.fit[raw["asset"]]
            dates, forecast_loss = daily(crps_composite, issue, allowed)
            primary["issues"], primary["forecast_crps"] = dates, forecast_loss
            if conditional is not None:
                dd, values = daily(np.nanmean(conditional[fold], 1), issue, allowed)
                np.testing.assert_array_equal(dd, dates)
                primary["conditional"] = values
    store[label] = primary
    np.savez_compressed(RUN / "scores" / f"{label}_development_dates.npz", **primary)
    save(RUN / "scores" / f"{label}.json", output)
    return output


def main():
    setup()
    assert read(RUN / "evaluation_complete.json")["status"] == "complete"
    assert not (RUN / "results.json").exists()
    cfg = read(CONFIG)
    datasets = {f: Dataset(f) for f in ("fit", "select", "calibrate", "development")}
    stress_contract(datasets)
    folder = RUN / "scores"
    folder.mkdir(exist_ok=True)
    zero = {}
    zero_conditional = {}
    for fold, data in datasets.items():
        raw = data.data
        p = np.zeros((len(raw["issue"]), 8))
        p[:, 3] = np.log(raw["ewma_rms"])
        p[:, 5:] = np.nan_to_num(raw["beta"])
        zero[fold] = p
        variance = (raw["ewma_rms"] / raw["return_scale"]) ** 2
        expected = np.stack(
            (
                np.zeros(len(p)),
                (variance - 1) / 2,
                (0.5 * variance - 0.5) / 1.5,
                np.zeros(len(p)),
            ),
            -1,
        )
        mask = obs_mask(raw["mask"])
        error = (
            (obs(raw["y"]) - expected[:, None]) / data.norm["conditional_scale"]
        ) ** 2
        counts = mask.sum(1)
        zero_conditional[fold] = np.divide(
            (error * mask).sum(1),
            counts,
            out=np.full(counts.shape, np.nan),
            where=counts > 0,
        )
    fit = datasets["fit"].data
    df_rows = {}
    for df in cfg["df_grid_fit_only"]:
        raw_scale = scales(zero["fit"], fit, df)
        df_rows[str(df)] = float(
            np.mean(
                [
                    daily(
                        -student_t.logpdf(
                            fit["targets"][:, k], df, scale=raw_scale[:, k]
                        ),
                        fit["issue"],
                        np.ones(len(fit["issue"]), bool),
                    )[1].mean()
                    for k in range(3)
                ]
            )
        )
    df = int(min(df_rows, key=df_rows.get))
    save(
        RUN / "forecast_readout_contract.json",
        {
            "at_utc": utc(),
            "source_sha256": sha(__file__),
            "common_df": df,
            "fit_only_zero_EWMA_NLL": df_rows,
            "scales": "issued log_risk20 head, t-scale RMS conversion; no teacher uncertainty",
            "calibration": "2020 fit CIKs only",
        },
    )
    primary, summaries = {}, {}
    summaries["ZERO_EWMA"] = score_one(
        "ZERO_EWMA", zero, zero_conditional, datasets, df, primary
    )
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            name = f"{arm}_{seed}"
            for kind in ("original", "replacement", "linear"):
                forecasts, conditional = {}, {}
                for fold in datasets:
                    with np.load(RUN / f"readouts/{name}/{fold}_{kind}.npz") as z:
                        forecasts[fold] = z["forecast"]
                        if "conditional_mse" in z.files:
                            conditional[fold] = z["conditional_mse"]
                label = f"{name}_{kind}"
                summaries[label] = score_one(
                    label,
                    forecasts,
                    conditional if conditional else None,
                    datasets,
                    df,
                    primary,
                )
        name = f"RAW_{seed}"
        forecasts, conditional = {}, {}
        for fold in datasets:
            with np.load(RUN / f"readouts/{name}/{fold}_replacement.npz") as z:
                forecasts[fold], conditional[fold] = z["forecast"], z["conditional_mse"]
        summaries[name] = score_one(name, forecasts, conditional, datasets, df, primary)
    for label in ("RAW_LINEAR", "LEGACY_SUP_R"):
        forecasts = {}
        for fold in datasets:
            path = RUN / (
                f"readouts/RAW_151151/{fold}_linear.npz"
                if label == "RAW_LINEAR"
                else f"references/{fold}_legacy_SUP_R.npz"
            )
            with np.load(path) as z:
                forecasts[fold] = z["forecast"]
        summaries[label] = score_one(label, forecasts, None, datasets, df, primary)
    historical = {}
    for fold in datasets:
        with np.load(RUN / f"references/{fold}_historical_quadratic.npz") as z:
            historical[fold] = z["conditional_mse"]
    summaries["HISTORICAL_QUADRATIC"] = score_one(
        "HISTORICAL_QUADRATIC", zero, historical, datasets, df, primary
    )
    comparison = {}
    for kind in ("original", "replacement", "linear"):
        for a, b in (("J", "D"), ("J", "F"), ("F", "D"), ("P", "D"), ("J", "P")):
            for metric in (
                ("forecast_crps",)
                if kind == "linear"
                else ("conditional", "forecast_crps")
            ):
                aa, bb = [], []
                for seed in cfg["seeds"]:
                    left, right = (
                        primary[f"{a}_{seed}_{kind}"],
                        primary[f"{b}_{seed}_{kind}"],
                    )
                    np.testing.assert_array_equal(left["issues"], right["issues"])
                    aa.append(left[metric])
                    bb.append(right[metric])
                probability = (
                    0.975
                    if a == "J" and b in ("D", "F") and metric == "conditional"
                    else 0.95
                )
                evidence = paired(
                    np.array(aa),
                    np.array(bb),
                    left["issues"],
                    126,
                    probability,
                    cfg["bootstrap_draws"],
                )
                evidence["block_sensitivities"] = {
                    str(block): paired(
                        np.array(aa),
                        np.array(bb),
                        left["issues"],
                        block,
                        probability,
                        cfg["bootstrap_draws"],
                    )
                    for block in cfg["block_sensitivities"]
                }
                comparison[f"{kind}_{a}_vs_{b}_{metric}"] = evidence
    positive = all(
        comparison[f"{kind}_J_vs_{baseline}_conditional"]["gain_percent"]
        >= 100 * cfg["minimum_primary_gain"]
        and comparison[f"{kind}_J_vs_{baseline}_conditional"]["interval_percent"][0] > 0
        for kind in ("original", "replacement")
        for baseline in ("D", "F")
    )
    fixed_positive = all(
        comparison[f"{kind}_F_vs_D_conditional"]["gain_percent"]
        >= 100 * cfg["minimum_primary_gain"]
        and comparison[f"{kind}_F_vs_D_conditional"]["interval_percent"][0] > 0
        for kind in ("original", "replacement")
    )
    campaign = read(RUN / "campaign_complete.json")
    decision = (
        "learned_target_positive_pilot"
        if positive
        else "statistical_target_only_lead"
        if fixed_positive
        else "no_demonstrated_response_target_benefit"
    )
    if not positive and not fixed_positive and campaign["boundary_still_improving"]:
        decision = "no_demonstrated_benefit_optimization_boundary_unresolved"
    arm_table = {}
    for arm in cfg["arms"]:
        arm_table[arm] = {}
        for kind in ("original", "replacement"):
            entries = [
                summaries[f"{arm}_{seed}_{kind}"]["folds"]["development"]["fit"][
                    "years"
                ]["all"]
                for seed in cfg["seeds"]
            ]
            arm_table[arm][kind] = {
                "conditional_four": np.mean(
                    [r["conditional_mse_four"] for r in entries], 0
                ),
                "conditional_composite": float(
                    np.mean([r["conditional_mse_composite"] for r in entries])
                ),
                "forecasts": {
                    str(h): {
                        k: float(
                            np.mean([r["forecast"][str(h)]["raw"][k] for r in entries])
                        )
                        for k in entries[0]["forecast"][str(h)]["raw"]
                    }
                    for h in HORIZONS
                },
            }
    save(
        RUN / "results.json",
        {
            "at_utc": utc(),
            "source_sha256": sha(__file__),
            "decision": decision,
            "learned_target_positive_pilot": positive,
            "statistical_target_positive_pilot": fixed_positive,
            "campaign_optimization_boundary_unresolved": campaign[
                "boundary_still_improving"
            ],
            "comparisons": comparison,
            "arm_table": arm_table,
            "df": df,
            "historical_teacher_detector_qualification": "unchanged, failed",
            "claim": "frozen learned-target auxiliary usefulness on inspected financial observations; not online EMA-JEPA or identity detection",
            "optimizer_updates_in_statistics": 0,
        },
    )
    print(
        {
            "decision": decision,
            "primary": {
                k: v
                for k, v in comparison.items()
                if k.startswith(("original_J", "replacement_J"))
                and k.endswith("conditional")
            },
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
