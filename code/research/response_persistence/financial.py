"""Adapter for the already-qualified historical panel and original-position labels."""

from __future__ import annotations

import numpy as np

from .core import issue_estimates


def asof_issue(data, issue):
    history = data.raw.history(int(issue), length=313)
    # The last slot is the unobserved issue-day bar. The prefix ends at t-1.
    if history["mask"][:, -1, 0].any() or history["context_mask"][-1, :3].any():
        raise ValueError("This study requires the frozen one-session source lag")
    r = np.where(history["mask"][:, :-1, 0], history["raw_returns"][:, :-1], np.nan).T
    f = np.where(history["context_mask"][:-1, :3], history["raw_factors"][:-1], np.nan)
    h = data.features(int(issue))
    state = issue_estimates(
        r, f, h["scale"], np.asarray(data.stats["factor_scale"]), h["present"]
    )
    return state


def matured_packet(data, issue, stage_end):
    """Preserve the original position across all sixty days, including action marks."""
    if issue + 61 >= len(data.sessions) or data.sessions[issue + 61] > stage_end:
        raise ValueError("Sixty-session labels and their source lag have not matured")
    n = len(data.asset_ids)
    returns = np.full((n, 60), np.nan)
    for j in range(n):
        if not data.stocks.active[issue, j]:
            continue
        try:
            returns[j] = data.stocks.path_returns(issue, issue + 60, j)
        except ValueError:
            # A missing quote need not invalidate every later endpoint. Entitlements
            # are always valued from the original issue; missing children stay unknown.
            wealth = np.full(61, np.nan)
            for k in range(61):
                try:
                    wealth[k] = data.stocks.value(issue, issue + k, j)
                except ValueError:
                    pass
            good = (
                np.isfinite(wealth[:-1]) & np.isfinite(wealth[1:]) & (wealth[:-1] > 0)
            )
            returns[j, good] = (wealth[1:][good] / wealth[:-1][good]) - 1
    f = data.raw.raw_factors[issue + 1 : issue + 61].copy()
    cutoff = data.raw.issue_times[
        np.searchsorted(data.sessions, stage_end, side="right") - 1
    ]
    factor_known = (
        data.raw.context_available_at[issue + 1 : issue + 61, :3] <= cutoff
    ).all(1)
    bar_known = (data.raw.available_at[issue + 1 : issue + 61, :, 0] <= cutoff).T
    active = data.stocks.active[issue + 1 : issue + 61].T
    valid = (
        np.isfinite(returns)
        & np.isfinite(f).all(1)[None]
        & factor_known[None]
        & bar_known
        & active
    )
    return returns, f, valid
