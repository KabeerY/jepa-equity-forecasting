"""Observable forecast scores. Date weighting belongs to the experiment runner."""

from __future__ import annotations

import numpy as np


def ensemble_crps(draws: np.ndarray, target: np.ndarray, *, fair: bool = False) -> np.ndarray:
    """Last axis is the ensemble; fair=True uses distinct-member U-statistic pairs."""
    x = np.asarray(draws, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if x.shape[:-1] != y.shape or x.shape[-1] < 2:
        raise ValueError("Ensemble/target shapes do not match")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite score input")
    count = x.shape[-1]
    coefficients = 2 * np.arange(1, count + 1) - count - 1
    denominator = count * (count - 1) if fair else count**2
    return (
        np.abs(x - y[..., None]).mean(axis=-1)
        - (np.sort(x, axis=-1) * coefficients).sum(axis=-1) / denominator
    )


def scorecard(draws: np.ndarray, target: np.ndarray) -> dict:
    x, y = np.asarray(draws), np.asarray(target)
    if len(y) == 0:
        return {"cases": 0, "status": "no_matured_outcomes"}
    crps = ensemble_crps(x, y)
    lo, median, hi = np.quantile(x, [0.1, 0.5, 0.9], axis=-1)
    probability = (x > 0).mean(axis=-1)
    return {
        "cases": int(y.size),
        "median_mae": float(np.abs(median - y).mean()),
        "no_change_mae": float(np.abs(y).mean()),
        "return_rmse": float(np.sqrt(np.mean((x.mean(axis=-1) - y) ** 2))),
        "sign_brier": float(np.mean((probability - (y > 0)) ** 2)),
        "sign_accuracy_zero_is_nonpositive": float(np.mean((median > 0) == (y > 0))),
        "coverage_80": float(np.mean((lo <= y) & (y <= hi))),
        "width_80": float((hi - lo).mean()),
        "crps": float(crps.mean()),
    }
