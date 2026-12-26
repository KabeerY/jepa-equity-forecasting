"""Observable, date-weighted forecast evidence; no training or selection by stress."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import ensemble_crps
from .objectives import query_weights
from .schema import digest


def fit_metric_reference(cases, outcomes, origins: np.ndarray, *, through: str) -> dict:
    names = np.flatnonzero(cases.fit_assets)
    observations = [[] for _ in cases.asset_ids]
    date_signs = []
    for t in origins:
        labels = outcomes.batch(np.asarray([t]), names, through=through)
        valid = labels.valid.numpy()[0]
        terminal = np.cumprod(1 + labels.daily.numpy()[0], axis=-1) - 1
        y = terminal[:, np.asarray([0, 4, 19])]
        if valid.any():
            date_signs.append((y[valid] > 0).mean(0))
        for n, value, ok in zip(names, y, valid, strict=True):
            if ok:
                observations[n].append(value)
    quantiles = np.full((len(cases.asset_ids), 3), np.nan)
    for n in names:
        if observations[n]:
            quantiles[n] = np.quantile(observations[n], 0.1, axis=0)
    pooled = np.nanmean(quantiles[names], axis=0)
    quantiles[~np.isfinite(quantiles).all(1)] = pooled
    f = cases.features
    dates = np.asarray(f.panel.sessions)
    use = (dates >= cases.formation) & (dates <= through)
    volatility = f.values[use][:, names, 5]
    available = (
        f.available_at[use][:, names, 5] <= f.issue_times[np.flatnonzero(dates <= through)[-1]]
    )
    bins = np.quantile(volatility[np.isfinite(volatility) & available], [1 / 3, 2 / 3])
    result = {
        "through": through,
        "fit_issuer_ids": list(cases.transforms.fit_issuer_ids),
        "co_loss_thresholds_10th_percentile": quantiles.tolist(),
        "sign_base_rate": np.mean(date_signs, axis=0).tolist(),
        "trailing_volatility_bins": bins.tolist(),
        "primary_crps": "empirical issued 512-member law; "
        "fair continuous-law estimate reported separately",
        "primary_product_lead": 0,
        "horizons": [1, 5, 20],
        "zero_sign": "nonpositive",
        "normalization": "frozen per-name fit mean absolute return; "
        "pooled fit issuer scale for heldout",
    }
    result["reference_hash"] = digest(result)
    return result


def _drawdown(daily: np.ndarray) -> np.ndarray:
    wealth = np.cumprod(1 + daily, axis=-1)
    peak = np.maximum.accumulate(
        np.concatenate([np.ones((*wealth.shape[:-1], 1)), wealth], axis=-1), axis=-1
    )[..., 1:]
    return (np.divide(wealth, peak, out=np.zeros_like(wealth), where=peak > 0) - 1).min(-1)


def score_panel(
    cases, outcomes, forecast, reference: dict, *, through: str
) -> tuple[list[dict], list[dict]]:
    origin = forecast.origin_index
    p, f, clock = cases.features.panel, cases.features, cases.clock
    daily, _, valid, reasons, availability = outcomes.packet(origin)
    boundary = clock.calendar.date_to_session(pd.Timestamp(through), direction="previous")
    cutoff = pd.Timestamp(clock.issue(boundary.strftime("%Y-%m-%d"))).value
    valid = (
        valid
        & forecast.supported
        & cases.present(origin)
        & cases.present(origin - 1)
        & (availability <= cutoff)
    )
    if clock.shift(p.sessions[origin], 21) > through:
        valid[:] = False
    paths = forecast.paths
    if not np.isfinite(paths).all() or np.any(paths < -1):
        raise ValueError("Invalid issued joint scenario law")
    terminal = np.cumprod(1 + paths, axis=-1) - 1
    actual = np.cumprod(1 + daily, axis=-1) - 1
    scales = cases.transforms.scales_for(cases.asset_ids)
    rows, joint_rows = [], []
    fit_names = np.flatnonzero(cases.fit_assets)
    query = query_weights(tuple(np.asarray(cases.asset_ids)[fit_names]))
    session_number = int(clock.sessions.get_loc(pd.Timestamp(p.sessions[origin])))
    for j, horizon in enumerate((1, 5, 20)):
        x, y = terminal[..., horizon - 1].T, actual[:, horizon - 1]
        lo, lower50, median, upper50, hi = np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9], axis=-1)
        probability = (x > 0).mean(-1)
        crps = ensemble_crps(x, y)
        fair = ensemble_crps(x, y, fair=True)
        for n, name in enumerate(cases.asset_ids):
            vol = f.values[forecast.issue_index, n, 5]
            admitted_vol = (
                f.available_at[forecast.issue_index, n, 5] <= f.issue_times[forecast.issue_index]
            )
            risk = (
                int(np.searchsorted(reference["trailing_volatility_bins"], vol))
                if np.isfinite(vol) and admitted_vol
                else None
            )
            row = {
                "origin": p.sessions[origin],
                "issue": p.sessions[forecast.issue_index],
                "session_number": session_number,
                "lead": forecast.lead,
                "horizon": horizon,
                "security_id": name,
                "issuer_id": cases.issuer_ids[n],
                "issuer_fold": "fit" if cases.fit_assets[n] else "heldout",
                "arm": forecast.model_id,
                "model_hash": forecast.model_hash,
                "year": int(p.sessions[origin][:4]),
                "risk_bucket": risk,
                "supported": bool(valid[n]),
                "unavailable_reason": None
                if valid[n]
                else (forecast.reasons[n] or reasons[n] or "paired_support_or_maturity"),
                "target_end": clock.shift(p.sessions[origin], horizon),
            }
            if valid[n]:
                rv = np.sum(paths[:, n, :horizon] ** 2, axis=-1)
                target_rv = np.sum(daily[n, :horizon] ** 2)
                dd = _drawdown(paths[:, n, :horizon])
                target_dd = _drawdown(daily[n, :horizon])
                reference_close = float(p.prices[origin, f.asset_indices[n], 3])
                row.update(
                    crps=float(crps[n]),
                    fair_crps=float(fair[n]),
                    normalized_crps=float(crps[n] / scales[n, j]),
                    median_return=float(median[n]),
                    target_return=float(y[n]),
                    median_mae=float(abs(median[n] - y[n])),
                    no_change_mae=float(abs(y[n])),
                    squared_mean_error=float((x[n].mean() - y[n]) ** 2),
                    equivalent_capital_mae=None
                    if forecast.lead
                    or p.available_at[origin, f.asset_indices[n]]
                    > f.issue_times[forecast.issue_index]
                    else float(reference_close * abs(median[n] - y[n])),
                    sign_probability=float(probability[n]),
                    positive_outcome=bool(y[n] > 0),
                    sign_brier=float((probability[n] - (y[n] > 0)) ** 2),
                    base_sign_brier=float((reference["sign_base_rate"][j] - (y[n] > 0)) ** 2),
                    sign_accuracy=float((median[n] > 0) == (y[n] > 0)),
                    coverage_50=float(lower50[n] <= y[n] <= upper50[n]),
                    width_50=float(upper50[n] - lower50[n]),
                    coverage_80=float(lo[n] <= y[n] <= hi[n]),
                    width_80=float(hi[n] - lo[n]),
                    lower_80=float(lo[n]),
                    upper_80=float(hi[n]),
                    pit_midrank=float(
                        ((x[n] < y[n]).sum() + 0.5 * (x[n] == y[n]).sum()) / len(x[n])
                    ),
                    floor_probability=float((x[n] == -1).mean()),
                    realized_variation_crps=float(ensemble_crps(rv, target_rv)),
                    drawdown_crps=float(ensemble_crps(dd, target_dd)),
                )
            rows.append(row)
        for split, queries in query.items():
            for q in queries:
                weights = np.asarray(q["weights"])
                legs = fit_names[weights != 0]
                available = bool(valid[legs].all())
                row = {
                    "origin": p.sessions[origin],
                    "session_number": session_number,
                    "lead": forecast.lead,
                    "horizon": horizon,
                    "arm": forecast.model_id,
                    "query_id": q["id"],
                    "query_split": split,
                    "supported": available,
                    "declared_legs": [cases.asset_ids[n] for n in legs],
                }
                if available:
                    payoff = terminal[:, fit_names, horizon - 1] @ weights
                    truth = actual[fit_names, horizon - 1] @ weights
                    row.update(
                        crps=float(ensemble_crps(payoff, truth)),
                        normalized_crps=float(
                            ensemble_crps(payoff, truth) / cases.transforms.pooled_target_scales[j]
                        ),
                    )
                    if len(legs) == 2:
                        a, b = legs
                        thresholds = np.asarray(reference["co_loss_thresholds_10th_percentile"])
                        co_loss = (
                            (terminal[:, a, horizon - 1] < thresholds[a, j])
                            & (terminal[:, b, horizon - 1] < thresholds[b, j])
                        ).mean()
                        observed = (actual[a, horizon - 1] < thresholds[a, j]) & (
                            actual[b, horizon - 1] < thresholds[b, j]
                        )
                        variogram = np.sqrt(
                            np.abs(terminal[:, a, horizon - 1] - terminal[:, b, horizon - 1])
                        ).mean()
                        row.update(
                            co_loss_brier=float((co_loss - observed) ** 2),
                            variogram_score=float(
                                (
                                    variogram
                                    - np.sqrt(abs(actual[a, horizon - 1] - actual[b, horizon - 1]))
                                )
                                ** 2
                            ),
                        )
                joint_rows.append(row)
    return rows, joint_rows


def aggregate(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {"status": "no_cases"}
    result = {
        "candidate_asset_horizons": len(frame),
        "supported_asset_horizons": int(frame.supported.sum()),
        "groups": [],
    }
    allowed = frame.loc[frame.supported].copy()
    if allowed.empty:
        return {**result, "status": "no_supported_outcomes"}
    metrics = [
        c
        for c in (
            "normalized_crps",
            "crps",
            "fair_crps",
            "median_mae",
            "no_change_mae",
            "squared_mean_error",
            "equivalent_capital_mae",
            "sign_brier",
            "base_sign_brier",
            "sign_accuracy",
            "coverage_50",
            "width_50",
            "coverage_80",
            "width_80",
            "pit_midrank",
            "floor_probability",
            "realized_variation_crps",
            "drawdown_crps",
        )
        if c in allowed
    ]
    for (lead, horizon, fold), group in allowed.groupby(["lead", "horizon", "issuer_fold"]):
        by_date = group.groupby("origin")[metrics].mean()
        values = by_date.mean().to_dict()
        values = {name: float(value) for name, value in values.items() if np.isfinite(value)}
        if "squared_mean_error" in values:
            values["return_rmse"] = values.pop("squared_mean_error") ** 0.5
        result["groups"].append(
            {
                "lead": int(lead),
                "horizon": int(horizon),
                "issuer_fold": fold,
                "dates": len(by_date),
                "asset_horizons": len(group),
                **values,
            }
        )
    # The product estimand uses revised lead zero, assets→dates→horizons.
    primary = allowed.loc[(allowed.lead == 0) & (allowed.issuer_fold == "fit")]
    result["primary_F"] = (
        float(
            primary.groupby(["horizon", "origin"])
            .normalized_crps.mean()
            .groupby("horizon")
            .mean()
            .mean()
        )
        if len(primary)
        else None
    )
    result["annual"] = []
    for (year, lead, horizon, fold), group in allowed.groupby(
        ["year", "lead", "horizon", "issuer_fold"]
    ):
        result["annual"].append(
            {
                "year": int(year),
                "lead": int(lead),
                "horizon": int(horizon),
                "issuer_fold": fold,
                "dates": int(group.origin.nunique()),
                "normalized_crps": float(group.groupby("origin").normalized_crps.mean().mean()),
            }
        )
    result["h_stride"] = []
    for (lead, horizon, fold), group in allowed.groupby(["lead", "horizon", "issuer_fold"]):
        selected = group.loc[group.session_number % horizon == 0]
        result["h_stride"].append(
            {
                "lead": int(lead),
                "horizon": int(horizon),
                "issuer_fold": fold,
                "dates": int(selected.origin.nunique()),
                "normalized_crps": float(selected.groupby("origin").normalized_crps.mean().mean())
                if len(selected)
                else None,
            }
        )
    return result


def paired_bootstrap(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    block: int = 60,
    resamples: int = 10000,
    seed: int = 61112081,
) -> dict:
    keys = ["seed", "origin", "security_id", "horizon", "lead"]
    a = left.loc[
        left.supported & (left.lead == 0) & (left.issuer_fold == "fit"),
        keys + ["normalized_crps", "session_number"],
    ]
    b = right.loc[
        right.supported & (right.lead == 0) & (right.issuer_fold == "fit"),
        keys + ["normalized_crps"],
    ]
    paired = a.merge(b, on=keys, suffixes=("_left", "_right"), validate="one_to_one")
    if paired.empty:
        return {"status": "no_common_supported_cases"}
    date_seed = (
        paired.groupby(["seed", "origin", "session_number", "horizon"])[
            ["normalized_crps_left", "normalized_crps_right"]
        ]
        .mean()
        .groupby(["seed", "origin", "session_number"])
        .mean()
    )
    all_seeds = sorted(paired.seed.unique().tolist())
    support = date_seed.reset_index().groupby("origin").seed.nunique()
    complete_dates = support[support == len(all_seeds)].index
    date_seed = date_seed.loc[date_seed.index.get_level_values("origin").isin(complete_dates)]
    by_date = date_seed.groupby(["origin", "session_number"]).mean().sort_index()
    values = by_date.to_numpy()
    numbers = by_date.index.get_level_values("session_number").to_numpy()
    groups = np.split(np.arange(len(values)), np.flatnonzero(np.diff(numbers) != 1) + 1)
    if not len(values):
        return {"status": "no_dates_shared_by_all_seeds"}
    rng = np.random.default_rng(seed)
    sampled = np.empty((resamples, 2))
    for first in range(0, resamples, 256):
        count = min(256, resamples - first)
        total = np.zeros((count, 2))
        for ids in groups:
            length = min(block, len(ids))
            starts = rng.integers(
                0, len(ids) - length + 1, size=(count, int(np.ceil(len(ids) / length)))
            )
            selected = (starts[..., None] + np.arange(length)).reshape(count, -1)[:, : len(ids)]
            total += values[ids[selected]].sum(1)
        sampled[first : first + count] = total / len(values)
    differences = sampled[:, 0] - sampled[:, 1]
    seed_values = date_seed.groupby("seed").mean()
    movable_blocks = any(len(g) > block for g in groups)
    return {
        "status": "descriptive_retrospective_paired_interval"
        if movable_blocks
        else "insufficient_contiguous_blocks_for_interval",
        "common_asset_horizons": len(paired),
        "dates": len(values),
        "seeds": all_seeds,
        "block_sessions": block,
        "resamples": resamples,
        "uninterrupted_segments": [len(g) for g in groups],
        "approximate_nonoverlapping_blocks": sum(len(g) / block for g in groups),
        "left_minus_right": float((values[:, 0] - values[:, 1]).mean()),
        "relative_difference": float(values[:, 0].mean() / values[:, 1].mean() - 1),
        "difference_ci95": np.quantile(differences, [0.025, 0.975]).tolist()
        if movable_blocks
        else None,
        "relative_ci95": np.quantile(sampled[:, 0] / sampled[:, 1] - 1, [0.025, 0.975]).tolist()
        if movable_blocks
        else None,
        "per_seed_difference": {
            str(k): float(v.normalized_crps_left - v.normalized_crps_right)
            for k, v in seed_values.iterrows()
        },
        "seed_losses_averaged_before_resampling": True,
        "stocks_and_seeds_are_not_independent_markets": True,
    }
