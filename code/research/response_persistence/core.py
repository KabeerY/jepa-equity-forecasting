"""As-of physical estimates and outcome-only conditional measurements."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln
from scipy.stats import t as student

ARMS = (
    "OLD252",
    "ROLLING252",
    "DISCOUNTED252",
    "UNCERTAINTY_SHRINK",
    "RECENT60",
    "SHRINK25",
    "SHRINK50",
    "SHRINK75",
    "EXTRAPOLATE",
)
CONTROLS = ("ROLLING252", "DISCOUNTED252", "UNCERTAINTY_SHRINK")
CANDIDATES = ("OLD252", "RECENT60", "SHRINK25", "SHRINK50", "SHRINK75", "EXTRAPOLATE")
METRICS = ("nll", "normalized_squared_error", "coverage80", "absolute_error")


@dataclass
class Estimate:
    beta: np.ndarray
    covariance: np.ndarray
    observations: int
    excitation: np.ndarray


def fit_window(factors, returns, unit, *, weights=None):
    """Centered ridge with calendar-index HAC(5); missing dates retain zero scores."""
    x, y = np.asarray(factors, float) / unit, np.asarray(returns, float)
    ok = np.isfinite(y) & np.isfinite(x).all(1)
    if ok.sum() < int(np.ceil(0.8 * len(y))):
        return None
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float).copy()
    w *= ok
    xx, yy = np.where(ok[:, None], x, 0), np.where(ok, y, 0)
    mx, my = (w[:, None] * xx).sum(0) / w.sum(), (w * yy).sum() / w.sum()
    xc, yc = np.where(ok[:, None], x - mx, 0), np.where(ok, y - my, 0)
    gram = xc.T @ (w[:, None] * xc)
    var = np.diag(gram) / w.sum()
    corr = gram / np.sqrt(np.diag(gram)[:, None] * np.diag(gram)[None, :]).clip(1e-30)
    if var.min() < 0.01 or np.linalg.eigvalsh(corr)[0] < 0.02:
        return None
    bread = np.linalg.inv(gram + 0.05 * np.diag(np.diag(gram)))
    beta = bread @ (xc.T @ (w * yc))
    residual = yc - xc @ beta
    scores = xc * (w * residual)[:, None]
    meat = scores.T @ scores
    for lag in range(1, 6):
        cross = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / 6) * (cross + cross.T)
    covariance = bread @ meat @ bread * ok.sum() / max(1, ok.sum() - 4)
    return Estimate(beta / unit, covariance / np.outer(unit, unit), int(ok.sum()), var)


def issue_estimates(returns, factors, risk, unit, present):
    """Only a 312-session admitted prefix enters this function; no future labels."""
    r, f = np.asarray(returns, float), np.asarray(factors, float)
    if r.shape[0] != 312 or f.shape != (312, 3):
        raise ValueError("Exactly 312 past exchange sessions are required")
    n = r.shape[1]
    beta = np.full((len(ARMS), n, 3), np.nan)
    stat = np.full(n, np.nan)
    covariance = np.full((n, 3, 3), np.nan)
    counts = np.zeros((n, 4), dtype=int)
    excited = np.full((n, 4, 3), np.nan)
    valid = np.zeros(n, bool)
    for j in range(n):
        if not present[j] or not np.isfinite(risk[j]) or risk[j] <= 0:
            continue
        fits = [
            fit_window(f[:252], r[:252, j], unit),
            fit_window(f[-60:], r[-60:, j], unit),
            fit_window(f[-252:], r[-252:, j], unit),
            fit_window(
                f[-252:],
                r[-252:, j],
                unit,
                weights=np.exp2(-np.arange(251, -1, -1) / 63),
            ),
        ]
        if any(v is None for v in fits):
            continue
        old, new, rolling, discounted = fits
        delta = new.beta - old.beta
        cov = old.covariance + new.covariance
        normalized = delta * unit
        noise = np.trace(cov * np.outer(unit, unit))
        shrink = np.clip(1 - noise / max(float(normalized @ normalized), 1e-20), 0, 1)
        beta[:, j] = np.stack(
            [
                old.beta,
                rolling.beta,
                discounted.beta,
                old.beta + shrink * delta,
                new.beta,
                old.beta + 0.25 * delta,
                old.beta + 0.5 * delta,
                old.beta + 0.75 * delta,
                old.beta + 2 * delta,
            ]
        )
        stat[j] = delta @ np.linalg.pinv(cov + np.eye(3) * 1e-12) @ delta
        covariance[j] = cov
        counts[j] = [v.observations for v in fits]
        excited[j] = [v.excitation for v in fits]
        valid[j] = True
    return {
        "beta": beta,
        "risk": np.asarray(risk),
        "statistic": stat,
        "covariance": covariance,
        "counts": counts,
        "excitation": excited,
        "issued_valid": valid,
        "input_present": np.asarray(present, dtype=bool),
    }


def conditional_metrics(beta, risk, returns, factors, valid, center, *, minimum=24):
    """Evaluate two disjoint outcome packets; factors here are not inference inputs."""
    mean = np.einsum("tf,anf->ant", np.nan_to_num(factors - center), beta)
    error = returns[None] - mean
    sigma = risk[None, :, None]
    z = error / sigma
    # Unit-variance Student-7: conventional t scale is sigma*sqrt(5/7).
    nll = (
        np.log(sigma)
        + 0.5 * np.log(5 * np.pi)
        + gammaln(3.5)
        - gammaln(4)
        + 4 * np.log1p(z * z / 5)
    )
    bound = student.ppf(0.9, 7) * np.sqrt(5 / 7)
    daily = np.stack([nll, z * z, (abs(z) <= bound).astype(float), abs(error)], -1)
    output = np.full((*beta.shape[:2], 2, 4), np.nan)
    supported = np.zeros((beta.shape[1], 2), bool)
    for b in range(2):
        mask = (
            valid[:, b * 30 : (b + 1) * 30]
            & np.isfinite(factors[b * 30 : (b + 1) * 30]).all(1)[None]
        )
        count = mask.sum(1)
        supported[:, b] = count >= minimum
        values = daily[..., b * 30 : (b + 1) * 30, :]
        total = np.where(mask[None, ..., None], values, 0).sum(-2)
        output[..., b, :] = np.divide(
            total,
            count[None, :, None],
            out=np.full_like(total, np.nan),
            where=count[None, :, None] > 0,
        )
    return output, supported


def stage_origins(sessions, start, end):
    """The last target bar and its one-session source lag mature inside the stage."""
    dates = np.asarray(sessions)
    return np.asarray(
        [
            i
            for i in range(312, len(dates) - 61)
            if start <= dates[i] <= end and dates[i + 61] <= end
        ],
        dtype=int,
    )


def date_average(values, valid, group):
    """D,A,N,B,M -> D,A,B,M, with common issuer support and equal dates."""
    mask = valid & group[None, :, None]
    count = mask.sum(1)
    total = np.where(mask[:, None, :, :, None], values, 0).sum(2)
    return np.divide(
        total,
        count[:, None, :, None],
        out=np.full_like(total, np.nan),
        where=count[:, None, :, None] > 0,
    )


def moving_interval(values, origins, *, length=60, draws=5000, seed=141114):
    """Paired moving blocks cannot jump an unsupported or missing calendar origin."""
    values, origins = np.asarray(values), np.asarray(origins)
    ok = np.isfinite(values)
    values, origins = values[ok], origins[ok]
    n = len(values)
    if n < length:
        return {"dates": n, "effective_blocks": n / length, "interval95": None}
    starts = np.asarray(
        [
            i
            for i in range(n - length + 1)
            if origins[i + length - 1] - origins[i] == length - 1
        ]
    )
    if not len(starts):
        return {"dates": n, "effective_blocks": n / length, "interval95": None}
    rng = np.random.default_rng(seed)
    chosen = rng.choice(starts, size=(draws, int(np.ceil(n / length))))
    sample = (
        values[chosen[..., None] + np.arange(length)].reshape(draws, -1)[:, :n].mean(1)
    )
    return {
        "dates": n,
        "effective_blocks": n / length,
        "mean": float(values.mean()),
        "interval95": np.quantile(sample, [0.025, 0.975]).tolist(),
        "eligible_block_starts": len(starts),
    }
