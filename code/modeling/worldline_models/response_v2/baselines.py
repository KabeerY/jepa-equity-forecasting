"""Forecasts from admitted past bars; the function has no target-storage argument."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .ledger import ObservationLedger
from .schema import ForecastCase, ForecastReceipt, digest
from .windows import SessionClock


def historical_draws(
    case: ForecastCase, ledger: ObservationLedger, clock: SessionClock, scenarios: int = 512
) -> tuple[np.ndarray, int]:
    rows = ledger.asof(case.issue_at, [case.security_id], ["close", "share_multiplier"])
    if any(row.field == "close" and row.price_basis != "as_traded_unadjusted" for row in rows):
        raise ValueError("adjusted_quote_requires_explicit_vintage_adapter")
    if any(
        row.field == "share_multiplier" and (row.value is None or row.value <= 0) for row in rows
    ):
        raise ValueError("unresolved_or_invalid_share_action")
    closes = {row.session: row.value for row in rows if row.field == "close"}
    splits = {row.session: row.value for row in rows if row.field == "share_multiplier"}
    dates = clock.span(clock.shift(case.issue_session, -252), case.issue_session)
    # No filling across IPOs, missing bars or a reserved-year gap.
    returns = []
    for previous, current in zip(dates[:-1], dates[1:], strict=True):
        if previous not in closes or current not in closes or current[:4] == "2021":
            returns.append(np.nan)
            continue
        start, end = closes[previous], closes[current]
        if start is None or end is None:
            returns.append(np.nan)
            continue
        if start <= 0 or end <= 0:
            raise ValueError("invalid_active_quote_requires_terminal_ledger")
        returns.append(end * splits.get(current, 1.0) / start - 1)
    x = np.asarray(returns)
    if np.isfinite(x).sum() < 63:
        raise ValueError("cold_start_fewer_than_63_returns")
    length = 21  # A shared path supports the lead-one 20-session forward interval.
    blocks = np.asarray(
        [
            x[i : i + length]
            for i in range(len(x) - length + 1)
            if np.isfinite(x[i : i + length]).all()
        ]
    )
    if len(blocks) < 40:
        raise ValueError("insufficient_contiguous_baseline_blocks")
    blocks = blocks - blocks.mean(axis=0, keepdims=True)
    seed = int(digest({"model": "fixture_historical_blocks_v1", "issue": case.issue_at})[:16], 16)
    rng = np.random.default_rng(seed)
    paths = blocks[rng.integers(len(blocks), size=scenarios)].clip(-1)
    selected = paths[:, case.lead : case.lead + case.horizon]
    return (1 + selected).prod(axis=1) - 1, seed


def issue_baseline(case: ForecastCase, ledger: ObservationLedger, clock: SessionClock) -> tuple:
    if case.evidence != "synthetic_fixture":
        raise ValueError("Financial source/data gate has not passed; fixture runner only")
    actual_hash = ledger.snapshot_hash(
        case.issue_at, [case.security_id], ["close", "share_multiplier"]
    )
    if actual_hash != case.snapshot_hash:
        raise ValueError("case_snapshot_does_not_match_admitted_inputs")
    draws, seed = historical_draws(case, ledger, clock)
    lo, median, hi = np.quantile(draws, [0.1, 0.5, 0.9])
    receipt = ForecastReceipt(
        case,
        "fixture_zero_drift_historical_blocks_v1",
        digest(
            {
                "block": 21,
                "history": 252,
                "scope": "synthetic_fixture_only",
                "code_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            }
        ),
        seed,
        len(draws),
        float(median),
        float(lo),
        float(hi),
        float((draws > 0).mean()),
    )
    return receipt, draws
