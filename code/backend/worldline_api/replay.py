from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from worldline_api.settings import Settings


def _finite(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _adjusted_close(frame: pd.DataFrame) -> pd.Series:
    return frame["adj_close"].fillna(frame["close"])


def build_event_response(
    settings: Settings,
    *,
    event_date: date,
    pre_sessions: int = 5,
    post_sessions: int = 5,
) -> dict[str, Any]:
    """Build an observed daily response window around one market event.

    This is a descriptive replay, not a causal estimate. The stock cross-section
    still uses the current-constituent prototype universe and is labelled as such.
    """

    stock_path = settings.processed_dir / "prices" / "sp500_stocks.parquet"
    market_path = settings.processed_dir / "prices" / "market_context.parquet"
    universe_path = settings.processed_dir / "universe_current.parquet"
    for required in (stock_path, market_path, universe_path):
        if not required.exists():
            raise RuntimeError(f"event replay dependency is missing: {required}")

    market = pd.read_parquet(
        market_path,
        columns=["date", "ticker", "close", "adj_close"],
        filters=[("ticker", "=", "SPY")],
    )
    market["date"] = pd.to_datetime(market["date"])
    market = market.sort_values("date").drop_duplicates("date", keep="last")
    if market.empty:
        raise RuntimeError("SPY history is unavailable for event replay")

    sessions = market["date"].reset_index(drop=True)
    target = pd.Timestamp(event_date)
    mapped_index = int(sessions.searchsorted(target, side="left"))
    if mapped_index >= len(sessions):
        raise ValueError("event occurs after the stored market history")
    start_index = mapped_index - pre_sessions
    end_index = mapped_index + post_sessions
    if start_index < 0 or end_index >= len(sessions):
        raise ValueError("stored history does not cover the requested event window")

    window_sessions = sessions.iloc[start_index : end_index + 1].reset_index(drop=True)
    base_index = pre_sessions - 1 if pre_sessions else 0
    base_session = window_sessions.iloc[base_index]
    first_session = window_sessions.iloc[0]
    last_session = window_sessions.iloc[-1]

    market_window = market[
        (market["date"] >= first_session) & (market["date"] <= last_session)
    ].copy()
    market_window["adjusted_close"] = _adjusted_close(market_window)
    spy = market_window.set_index("date")["adjusted_close"].reindex(window_sessions)
    spy_base = spy.loc[base_session]
    spy_response = (spy / spy_base - 1.0) * 100.0

    prices = pd.read_parquet(
        stock_path,
        columns=["date", "ticker", "close", "adj_close"],
        filters=[
            ("date", ">=", first_session.to_pydatetime()),
            ("date", "<=", last_session.to_pydatetime()),
        ],
    )
    prices["date"] = pd.to_datetime(prices["date"])
    prices["adjusted_close"] = _adjusted_close(prices)
    panel = prices.pivot_table(
        index="date",
        columns="ticker",
        values="adjusted_close",
        aggfunc="last",
    ).reindex(window_sessions)
    baseline = panel.loc[base_session]
    valid_baseline = baseline.where(baseline > 0)
    stock_response = panel.divide(valid_baseline, axis="columns").sub(1.0).mul(100.0)
    cross_section_median = stock_response.median(axis=1, skipna=True)

    terminal = stock_response.iloc[-1].dropna().rename("response").reset_index()
    universe = pd.read_parquet(
        universe_path,
        columns=["ticker", "company", "sector"],
    )
    terminal = terminal.merge(universe, on="ticker", how="left")
    terminal["absolute_response"] = terminal["response"].abs()
    terminal = terminal.sort_values(
        ["absolute_response", "ticker"], ascending=[False, True]
    ).head(24)

    offsets = range(-pre_sessions, post_sessions + 1)
    axis = ["EVENT" if offset == 0 else f"t{offset:+d}" for offset in offsets]
    reactions = [
        {
            "ticker": str(row.ticker),
            "company": None if pd.isna(row.company) else str(row.company),
            "sector": None if pd.isna(row.sector) else str(row.sector),
            "response": _finite(row.response),
        }
        for row in terminal.itertuples(index=False)
    ]
    return {
        "event_date": event_date.isoformat(),
        "mapped_session": pd.Timestamp(window_sessions.iloc[pre_sessions]).date().isoformat(),
        "base_session": pd.Timestamp(base_session).date().isoformat(),
        "window_dates": [pd.Timestamp(value).date().isoformat() for value in window_sessions],
        "axis": axis,
        "spy_cumulative_return": [_finite(value) for value in spy_response],
        "cross_section_median_return": [
            _finite(value) for value in cross_section_median
        ],
        "reactions": reactions,
        "coverage": {
            "terminal_entities": int(stock_response.iloc[-1].notna().sum()),
            "target_securities": int(universe["ticker"].nunique()),
        },
        "truth_note": (
            "Observed adjusted-close replay relative to t-1. Descriptive, not causal; "
            "the stock median uses the current-constituent prototype panel."
        ),
    }
