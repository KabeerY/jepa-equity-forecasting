"""Point-in-time, two-window robust comparison against eight simulated mechanisms."""

from __future__ import annotations

import json

import numpy as np

from review_change import HERE, RUN
from worldline_models.company_response_v3_1.detector import WORLDS, wilson


def panel(stats, seed, world):
    rng = np.random.default_rng(seed)
    days = 569
    factor_unit = np.asarray(stats["factor_scale"])
    f = rng.normal(size=(days, 3)) * factor_unit
    logvol = np.zeros(days)
    for t in range(1, days):
        logvol[t] = 0.9 * logvol[t - 1] + rng.normal(0, 0.08)
    beta = rng.normal(0, 0.4, (8, 3)) + [1, 0, 0]
    errors = rng.standard_t(7, (days, 8)) * np.sqrt(5 / 7)
    changed = slice(508, None)
    if world == "market_volatility":
        f[changed, 0] *= 2
    if world == "weak_excitation":
        f[:, 2] *= 0.02
    if world == "issuer_residual_scale":
        errors[changed, 0] *= 2
    r = f @ beta.T + 0.65 * stats["pooled_scale"] * np.exp(logvol[:, None]) * errors
    count = {"issuer_slope": 1, "common_slope": 8, "sector_slope": 3}.get(world, 0)
    r[changed, :count] += 0.45 * f[changed, :1]
    if world == "missingness":
        r[rng.uniform(size=r.shape) < np.linspace(0, 0.12, days)[:, None]] = np.nan
    return f / factor_unit, r[:, 0] - np.mean(r[:, 1:], axis=1)


def fit_window(x, y):
    ok = np.isfinite(y) & np.isfinite(x).all(axis=1)
    if ok.mean() < 0.80:
        return None
    x, y = x[ok], y[ok]
    if np.linalg.eigvalsh(np.cov(x.T))[0] < 0.10:
        return None
    x = np.column_stack([np.ones(len(x)), x])
    coefficient = np.linalg.lstsq(x, y, rcond=None)[0]
    for _ in range(20):
        residual = y - x @ coefficient
        scale = max(1e-8, 1.4826 * np.median(np.abs(residual - np.median(residual))))
        limit = 1.345 * scale
        weight = np.minimum(1, limit / np.maximum(np.abs(residual), 1e-12))
        updated = np.linalg.solve(x.T @ (weight[:, None] * x), x.T @ (weight * y))
        precision = np.linalg.norm(updated - coefficient)
        coefficient = updated
        if precision < 1e-8:
            break
    error = y - x @ coefficient
    psi = np.clip(error, -limit, limit)
    bread = np.linalg.inv(x.T @ ((np.abs(error) < limit)[:, None] * x))
    covariance = bread @ (x.T @ (psi[:, None] ** 2 * x)) @ bread
    covariance *= len(y) / (len(y) - len(coefficient))
    return coefficient[1:], covariance[1:, 1:]


def scores(stats, seed, world):
    x, y = panel(stats, seed, world)
    result = np.full(5, np.nan)
    for k, issue in enumerate(range(564, 569)):
        old = fit_window(x[issue - 312 : issue - 60], y[issue - 312 : issue - 60])
        new = fit_window(x[issue - 60 : issue], y[issue - 60 : issue])
        if old is not None and new is not None:
            diff = new[0] - old[0]
            result[k] = diff @ np.linalg.solve(old[1] + new[1], diff)
    return result


def rates(scores, cutoff):
    ok = np.isfinite(scores)
    n = int(ok.sum())
    hits = int((scores[ok] > cutoff).sum())
    return {
        "eligible": n,
        "alerts": hits,
        "rate": hits / n if n else None,
        "wilson95": wilson(hits, n),
    }


if __name__ == "__main__":
    stats = json.loads((RUN / "inputs_final/manifest.json").read_text())["stats"]
    cal = np.stack([scores(stats, 761114 + i, "stable") for i in range(512)])
    assert np.isfinite(cal).all()
    cutoffs = np.quantile(
        np.stack([cal[:, 0], np.sort(cal, axis=1)[:, -3]]),
        0.95,
        axis=1,
        method="higher",
    )
    out = {
        "worlds": {},
        "thresholds": cutoffs.tolist(),
        "calibration_seed": 761114,
        "evaluation_seed": 861114,
    }
    for world in WORLDS:
        vals = np.stack([scores(stats, 861114 + i, world) for i in range(512)])
        med = np.median(
            vals, axis=1
        )  # NaN when any of five required anchors cannot be assessed.
        out["worlds"][world] = {
            "first": rates(vals[:, 0], cutoffs[0]),
            "episode": rates(med, cutoffs[1]),
        }
        print(world, out["worlds"][world]["first"], flush=True)
    v = out["worlds"]
    out["first_gate"] = bool(
        v["market_volatility"]["first"]["wilson95"][1] <= 0.075
        and v["issuer_slope"]["first"]["rate"] >= 0.70
        and v["issuer_slope"]["first"]["eligible"] >= 0.8 * 512
    )
    (HERE / "physical_review.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
