"""Separate empirical display overlays; never alter the issued joint law or CRPS."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .schema import digest


def weighted_quantile(values: np.ndarray, weights: np.ndarray, level: float) -> float:
    order = np.argsort(values, kind="stable")
    x, w = values[order], weights[order]
    return float(x[min(int(np.searchsorted(np.cumsum(w) / w.sum(), level)), len(x) - 1)])


def fit_display_calibration(
    frame: pd.DataFrame, *, start: str, end: str, width_floor: float = 1e-6
) -> dict:
    data = frame.loc[
        frame.supported
        & (frame.lead == 0)
        & (frame.issuer_fold == "fit")
        & (frame.origin >= start)
        & (frame.origin <= end)
    ].copy()
    result = {
        "scope": "empirical display overlay only; raw joint law and primary scores unchanged",
        "start": start,
        "end": end,
        "width_floor": width_floor,
        "horizons": {},
        "sign_probability_clip": 1 / 1024,
        "logistic_slope_ridge": 1.0,
        "date_weighting": "equal dates then assets",
    }
    for horizon in (1, 5, 20):
        group = data.loc[data.horizon == horizon]
        dates = int(group.origin.nunique())
        item = {"dates": dates, "cases": len(group)}
        if dates < 40:
            item.update(status="withheld_fewer_than_40_mature_dates")
            result["horizons"][str(horizon)] = item
            continue
        weight = (1 / group.groupby("origin").origin.transform("size")).to_numpy()
        width = np.maximum(group.upper_80.to_numpy() - group.lower_80.to_numpy(), width_floor)
        y = group.target_return.to_numpy()
        u = np.maximum(group.lower_80.to_numpy() - y, y - group.upper_80.to_numpy()) / width
        item.update(
            status="interval_overlay_available",
            interval_expansion=max(0, weighted_quantile(u, weight, 0.8)),
        )
        labels = group.positive_outcome.to_numpy(float)
        if np.unique(labels).size < 2:
            item["sign_status"] = "withheld_single_class"
        else:
            p = np.clip(group.sign_probability.to_numpy(), 1 / 1024, 1 - 1 / 1024)
            x = np.column_stack([np.ones(len(p)), logit(p)])
            beta = np.array([logit(np.average(labels, weights=weight)), 0.0])
            converged = False
            for _ in range(100):
                fitted = expit(x @ beta)
                gradient = x.T @ (weight * (fitted - labels)) + np.array([0, beta[1]])
                hessian = x.T @ (x * (weight * fitted * (1 - fitted))[:, None]) + np.diag(
                    [1e-10, 1.0]
                )
                delta = np.linalg.solve(hessian, gradient)
                # A fixed damping cap avoids diverging updates on nearly separated signs.
                delta *= min(1, 5 / max(float(np.linalg.norm(delta)), 1e-12))
                beta -= delta
                if np.linalg.norm(delta) < 1e-8:
                    converged = True
                    break
            stable = converged and np.isfinite(beta).all() and np.linalg.cond(hessian) < 1e10
            item["sign_status"] = "available" if stable else "withheld_unstable_logistic_fit"
            if stable:
                item["sign_intercept_slope"] = beta.tolist()
        result["horizons"][str(horizon)] = item
    result["calibration_hash"] = digest(result)
    return result


def apply_display_calibration(frame: pd.DataFrame, calibration: dict) -> pd.DataFrame:
    result = frame.copy(deep=True)
    for horizon in (1, 5, 20):
        item = calibration["horizons"][str(horizon)]
        selected = (result.horizon == horizon) & result.supported
        if "interval_expansion" in item:
            width = np.maximum(
                result.loc[selected, "upper_80"] - result.loc[selected, "lower_80"],
                calibration["width_floor"],
            )
            lower = result.loc[selected, "lower_80"] - item["interval_expansion"] * width
            upper = result.loc[selected, "upper_80"] + item["interval_expansion"] * width
            result.loc[selected, "display_lower_80"] = lower
            result.loc[selected, "display_upper_80"] = upper
            result.loc[selected, "display_coverage_80"] = (
                (lower <= result.loc[selected, "target_return"])
                & (result.loc[selected, "target_return"] <= upper)
            ).astype(float)
        if item.get("sign_status") == "available":
            intercept, slope = item["sign_intercept_slope"]
            p = result.loc[selected, "sign_probability"].clip(
                calibration["sign_probability_clip"], 1 - calibration["sign_probability_clip"]
            )
            calibrated = expit(intercept + slope * logit(p))
            result.loc[selected, "display_sign_probability"] = calibrated
            result.loc[selected, "display_sign_brier"] = (
                calibrated - result.loc[selected, "positive_outcome"]
            ) ** 2
    return result
