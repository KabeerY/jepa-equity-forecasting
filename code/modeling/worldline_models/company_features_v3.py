"""As-of company response features in decimal capital-return units."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .response_v2.features import FeaturePanel

VERSION = "company_response_features_v3.0"
STOCK = (
    "capital_return_1",
    "capital_std_20",
    "quote_high_low_range",
    "capital_drawdown_60",
    "equity_loading_252",
    "duration_loading_252",
    "credit_loading_252",
    "residual_std_252",
)
MARKET = ("equity", "duration", "credit", "equity_std_20", "duration_std_20", "credit_std_20")


@dataclass(frozen=True)
class IssueFeatures:
    stock: np.ndarray  # N,L,F
    stock_observed: np.ndarray
    stock_age_sessions: np.ndarray
    market: np.ndarray  # L,C
    market_observed: np.ndarray
    market_age_sessions: np.ndarray
    factor_counts: np.ndarray  # N,L joint observations underlying the slow estimate


def _age(mask):
    """Sessions since the latest eligible value. Unknown prehistory has age 252."""
    ages = np.empty(mask.shape, dtype=np.uint16)
    age = np.full(mask.shape[1:], 252)
    for t, observed in enumerate(mask):
        age = np.where(observed, 0, np.minimum(252, age + 1))
        ages[t] = age
    return ages


def _loadings(r, f):
    """A rolling centered cross-product fit per security, using joint valid dates only."""
    valid = np.isfinite(r) & np.isfinite(f).all(1)[:, None]
    nassets = r.shape[1]
    load = np.full((*r.shape, 4), np.nan)
    counts = np.zeros(r.shape, dtype=np.uint16)
    for i in range(nassets):
        x = np.column_stack([f, r[:, i]])
        mask = valid[:, i]
        safe = np.where(mask[:, None], x, 0.0)
        outer = safe[:, :, None] * safe[:, None, :]

        def moving_sum(values):
            cum = np.concatenate([np.zeros_like(values[:1]), values.cumsum(0)])
            return cum[252:] - cum[:-252]

        count = moving_sum(mask.astype(int))
        if len(count) == 0:
            continue
        # A lagged feed may leave the most recent bar unavailable, even though the
        # trailing window still has 202 observations. Do not report a fresh source value.
        counts[251:, i] = count
        accepted = (count >= 202) & mask[251:]
        if not accepted.any():
            continue
        moments = moving_sum(outer)[accepted]
        mean_sum = moving_sum(safe)[accepted]
        s = (
            moments - mean_sum[:, :, None] * mean_sum[:, None, :] / count[accepted, None, None]
        ) / count[accepted, None, None]
        xc = s[:, :3, :3]
        diag = np.diagonal(xc, axis1=1, axis2=2)
        scale = np.sqrt(np.maximum(diag, 1e-12))
        corr = xc / (scale[:, :, None] * scale[:, None, :])
        # A ridge solution can exist when the series has no information in one direction.
        excited = (diag.min(1) > 1e-10) & (np.linalg.eigvalsh(corr)[:, 0] >= 0.02)
        if not excited.any():
            continue
        xc = xc[excited]
        xy = s[excited, :3, 3]
        penalty = 0.05 * np.eye(3)[None] * diag[excited, None, :]
        beta = np.linalg.solve(xc + penalty, xy[..., None])[..., 0]
        var = s[excited, 3, 3] - 2 * (beta * xy).sum(1) + np.einsum("bi,bij,bj->b", beta, xc, beta)
        idx = 251 + np.flatnonzero(accepted)[excited]
        load[idx, i, :3] = beta
        load[idx, i, 3] = np.sqrt(np.maximum(var, 0.0))
    return load, counts


def at_issue(panel: FeaturePanel, issue: int, length: int = 126) -> IssueFeatures:
    if length < 1:
        raise ValueError("History length must be positive")
    # Include warm-up for the longest estimator and the missing-age cap; the upstream
    # as-of method enforces release times, trailing boundaries and discontinuity masks.
    h = panel.history(issue, length=length + 504)
    r = np.where(h["mask"][..., 0], h["raw_returns"], np.nan).T
    f = np.where(h["context_mask"][:, :3], h["raw_factors"], np.nan)
    quotes = np.where(h["mask"][..., 3], h["values"][..., 3], np.nan).T
    vol = pd.DataFrame(r).rolling(20, min_periods=20).std(ddof=0).to_numpy()
    # Drawdown uses 60 returns and the starting value. Terminal outcomes use the exit ledger.
    positive = np.isfinite(r) & (r > -1)
    log_r = np.log1p(np.where(positive, r, 0.0))
    level = np.cumsum(log_r, axis=0)
    level = np.vstack([np.zeros_like(level[:1]), level])
    high = pd.DataFrame(level).rolling(61, min_periods=61).max().to_numpy()[1:]
    dd = np.expm1(level[1:] - high)
    complete = pd.DataFrame(positive).rolling(60, min_periods=60).sum().to_numpy() == 60
    dd = np.where(complete, dd, np.nan)
    load, count = _loadings(r, f)
    raw = np.concatenate([np.stack([r, vol, quotes, dd], axis=-1), load], axis=2)
    context = np.concatenate(
        [f, pd.DataFrame(f).rolling(20, min_periods=20).std(ddof=0).to_numpy()], axis=1
    )

    def pack(x):
        m = np.isfinite(x)
        a = _age(m)
        return (np.where(m, x, 0.0)[-length:].astype(np.float32), m[-length:], a[-length:])

    x, m, a = pack(raw)
    c, cm, ca = pack(context)
    return IssueFeatures(
        x.transpose(1, 0, 2),
        m.transpose(1, 0, 2),
        a.transpose(1, 0, 2),
        c,
        cm,
        ca,
        count[-length:].T,
    )
