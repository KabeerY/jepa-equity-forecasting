from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from worldline_api.settings import Settings
from worldline_api.storage import (
    read_json,
    sha256_file,
    utc_now_iso,
    write_json_atomic,
    write_parquet_atomic,
)


def _clean(value: Any) -> Any:
    if value is None or value is pd.NaT or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [{key: _clean(value) for key, value in row.items()} for row in frame.to_dict("records")]


def _latest_value(frame: pd.DataFrame, ticker: str, column: str) -> float | None:
    rows = frame[frame["ticker"] == ticker].dropna(subset=[column]).sort_values("date")
    if rows.empty:
        return None
    return float(rows.iloc[-1][column])


def _market_entry(frame: pd.DataFrame, ticker: str) -> dict[str, Any] | None:
    rows = frame[frame["ticker"] == ticker].sort_values("date")
    if rows.empty:
        return None
    adjusted = rows["adj_close"].fillna(rows["close"])
    latest = rows.iloc[-1]
    day = (adjusted.iloc[-1] / adjusted.iloc[-2] - 1) * 100 if len(rows) >= 2 else None
    month = (adjusted.iloc[-1] / adjusted.iloc[-21] - 1) * 100 if len(rows) >= 21 else None
    return {
        "ticker": ticker,
        "date": pd.Timestamp(latest["date"]).date().isoformat(),
        "close": _clean(float(latest["close"])) if pd.notna(latest["close"]) else None,
        "adjusted_close": _clean(float(adjusted.iloc[-1])),
        "return_1d": _clean(day),
        "return_20d": _clean(month),
    }


def _format_change(value: float | None, suffix: str = "%") -> str:
    if value is None:
        return "N/A"
    return f"{value:+.2f}{suffix}"


def _stock_features(
    prices: pd.DataFrame, universe: pd.DataFrame, market_prices: pd.DataFrame, as_of: date
) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = prices[pd.to_datetime(prices["date"]).dt.date <= as_of].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values(["ticker", "date"]).reset_index(drop=True)
    frame["adjusted_close"] = frame["adj_close"].fillna(frame["close"])
    grouped = frame.groupby("ticker", group_keys=False)
    frame["return_1d"] = grouped["adjusted_close"].pct_change(fill_method=None)
    for days in (5, 20, 60, 252):
        frame[f"return_{days}d"] = grouped["adjusted_close"].pct_change(
            periods=days, fill_method=None
        )
    frame["volatility_20d"] = grouped["return_1d"].transform(
        lambda values: values.rolling(20, min_periods=10).std() * np.sqrt(252)
    )
    frame["volatility_60d"] = grouped["return_1d"].transform(
        lambda values: values.rolling(60, min_periods=30).std() * np.sqrt(252)
    )
    frame["dollar_volume"] = frame["close"] * frame["volume"]
    frame["avg_dollar_volume_20d"] = grouped["dollar_volume"].transform(
        lambda values: values.rolling(20, min_periods=5).mean()
    )
    frame["avg_volume_20d"] = grouped["volume"].transform(
        lambda values: values.rolling(20, min_periods=5).mean()
    )
    frame["volume_multiple"] = frame["volume"] / frame["avg_volume_20d"]
    frame["distance_from_20d_high"] = (
        frame["adjusted_close"]
        / grouped["adjusted_close"].transform(lambda values: values.rolling(20, 5).max())
        - 1
    )

    latest = frame.groupby("ticker", as_index=False).tail(1).copy()
    availability = (
        frame.groupby("ticker")["date"]
        .agg(
            first_price_in_panel="min",
            last_price_in_panel="max",
            price_observations="size",
        )
        .reset_index()
    )
    latest["momentum"] = latest["return_252d"].sub(latest["return_20d"]).rank(pct=True) * 100
    latest["liquidity"] = latest["avg_dollar_volume_20d"].rank(pct=True) * 100

    beta_by_ticker: dict[str, float] = {}
    spy = market_prices[market_prices["ticker"] == "SPY"].sort_values("date").copy()
    if not spy.empty:
        spy["market_return"] = spy["adj_close"].fillna(spy["close"]).pct_change(fill_method=None)
        market_return = spy.set_index(pd.to_datetime(spy["date"]))["market_return"]
        for ticker, stock in frame.groupby("ticker"):
            joined = (
                pd.concat(
                    [stock.set_index("date")["return_1d"].rename("stock"), market_return], axis=1
                )
                .dropna()
                .tail(60)
            )
            if len(joined) >= 30 and joined["market_return"].var() > 0:
                beta_by_ticker[ticker] = float(
                    joined["stock"].cov(joined["market_return"]) / joined["market_return"].var()
                )
    latest["beta"] = latest["ticker"].map(beta_by_ticker)

    universe_columns = [
        column
        for column in (
            "ticker",
            "company",
            "sector",
            "sub_industry",
            "cik",
            "date_added",
            "membership_status",
        )
        if column in universe.columns
    ]
    latest = latest.merge(availability, on="ticker", how="left")
    latest = latest.merge(universe[universe_columns], on="ticker", how="left")
    if "date_added" not in latest:
        latest["date_added"] = pd.NaT
    if "membership_status" not in latest:
        latest["membership_status"] = "current_snapshot"
    latest["price"] = latest["close"]
    latest["day"] = latest["return_1d"] * 100
    latest["week"] = latest["return_5d"] * 100
    latest["month"] = latest["return_20d"] * 100
    latest["volatility"] = latest["volatility_20d"] * 100
    latest["event"] = "—"
    latest["as_of"] = latest["date"].dt.date.astype(str)
    latest["first_price_in_panel"] = latest["first_price_in_panel"].dt.date.astype(str)
    latest["last_price_in_panel"] = latest["last_price_in_panel"].dt.date.astype(str)
    output_columns = [
        "ticker",
        "company",
        "sector",
        "sub_industry",
        "cik",
        "date_added",
        "membership_status",
        "first_price_in_panel",
        "last_price_in_panel",
        "price_observations",
        "as_of",
        "price",
        "adjusted_close",
        "day",
        "week",
        "month",
        "return_60d",
        "return_252d",
        "volatility",
        "volatility_60d",
        "volume",
        "volume_multiple",
        "avg_dollar_volume_20d",
        "distance_from_20d_high",
        "beta",
        "momentum",
        "liquidity",
        "event",
    ]
    latest = latest[output_columns].sort_values("ticker").reset_index(drop=True)
    latest["coverage_is_fresh"] = pd.to_datetime(latest["as_of"]).dt.date >= as_of - timedelta(
        days=7
    )
    audit = {
        "history_start": frame["date"].min().date().isoformat(),
        "history_end": frame["date"].max().date().isoformat(),
        "history_rows": len(frame),
        "price_entities": int(frame["ticker"].nunique()),
        "latest_entities": len(latest),
        "fresh_entities": int(latest["coverage_is_fresh"].sum()),
    }
    return latest, audit


def _available_macro_frame(path: Path, *, as_of: date) -> tuple[pd.DataFrame, pd.Timestamp]:
    decision_cutoff = (
        pd.Timestamp(as_of).tz_localize("America/New_York") + timedelta(hours=17)
    ).tz_convert("UTC")
    if not path.exists():
        return pd.DataFrame(), decision_cutoff
    frame = pd.read_parquet(path)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["available_at"] = pd.to_datetime(frame["available_at"], utc=True)
    frame = frame[
        (frame["date"].dt.date <= as_of) & (frame["available_at"] <= decision_cutoff)
    ].dropna(subset=["value"])
    return frame, decision_cutoff


def _macro_latest(frame: pd.DataFrame, series_id: str) -> dict[str, Any] | None:
    if frame.empty:
        return None
    rows = frame[frame["series_id"] == series_id].sort_values(["available_at", "date"])
    if rows.empty:
        return None
    keep = [
        column
        for column in (
            "series_id",
            "name",
            "date",
            "value",
            "unit",
            "available_at",
            "retrieved_at",
            "source",
            "provider",
            "provider_series",
            "revision_mode",
            "research_tier",
            "fallback_used",
        )
        if column in rows
    ]
    return _records(rows.tail(1)[keep])[0]


def build_market_snapshot(
    settings: Settings,
    *,
    as_of: date,
    persist: bool = True,
    include_input_hashes: bool = True,
) -> dict[str, Any]:
    universe_path = settings.processed_dir / "universe_current.parquet"
    stock_path = settings.processed_dir / "prices" / "sp500_stocks.parquet"
    market_path = settings.processed_dir / "prices" / "market_context.parquet"
    event_path = settings.processed_dir / "events" / "usmpd.parquet"
    macro_path = settings.processed_dir / "context" / "macro_context.parquet"
    for required in (universe_path, stock_path, market_path):
        if not required.exists():
            raise RuntimeError(f"snapshot dependency is missing: {required}")

    universe = pd.read_parquet(universe_path)
    prices = pd.read_parquet(stock_path)
    market_prices = pd.read_parquet(market_path)
    # Replay must apply the same cutoff to cross-asset cards as to company prices.
    # _market_entry reads the final row of its input, including trailing returns.
    market_prices = market_prices[
        pd.to_datetime(market_prices["date"]).dt.date <= as_of
    ].copy()
    latest, audit = _stock_features(prices, universe, market_prices, as_of)

    latest_day = latest["day"].dropna()
    advancing = int((latest_day > 0).sum())
    declining = int((latest_day < 0).sum())
    breadth = float((latest_day > 0).mean() * 100) if not latest_day.empty else None
    dispersion = float(latest_day.std()) if len(latest_day) > 1 else None

    context_tickers = [
        "SPY",
        "QQQ",
        "IWM",
        "DIA",
        "^VIX",
        "^VIX3M",
        "DX-Y.NYB",
        "CL=F",
        "GLD",
        "TLT",
        "HYG",
        "LQD",
        "XLK",
        "XLF",
        "XLV",
        "XLY",
        "XLP",
        "XLE",
        "XLI",
        "XLB",
        "XLU",
        "XLRE",
        "XLC",
        "IYR",
        "IYZ",
    ]
    market_context = {
        ticker: entry
        for ticker in context_tickers
        if (entry := _market_entry(market_prices, ticker)) is not None
    }
    macro_frame, decision_cutoff = _available_macro_frame(macro_path, as_of=as_of)
    macro_context = (
        {
            series_id: record
            for series_id in sorted(macro_frame["series_id"].unique())
            if (record := _macro_latest(macro_frame, series_id)) is not None
        }
        if not macro_frame.empty
        else {}
    )
    ten_year_record = macro_context.get("treasury_10y")
    two_year_record = macro_context.get("treasury_2y")
    ten_year = None if ten_year_record is None else float(ten_year_record["value"])
    two_year = None if two_year_record is None else float(two_year_record["value"])
    curve = ten_year - two_year if ten_year is not None and two_year is not None else None
    hyg_month = market_context.get("HYG", {}).get("return_20d")
    lqd_month = market_context.get("LQD", {}).get("return_20d")
    credit_proxy = (
        float(hyg_month) - float(lqd_month)
        if hyg_month is not None and lqd_month is not None
        else None
    )

    events: list[dict[str, Any]] = []
    if event_path.exists():
        event_frame = pd.read_parquet(event_path)
        event_frame = event_frame[
            pd.to_datetime(event_frame["event_date"]).dt.date <= as_of
        ].sort_values("event_time_et")
        keep = [
            column
            for column in (
                "event_date",
                "event_time_et",
                "event_time_utc",
                "sep",
                "unscheduled",
                "pc",
                "mp1",
                "mp2",
                "ust2y",
                "ust10y",
                "sp500",
                "dxy",
                "event_family",
            )
            if column in event_frame.columns
        ]
        events = _records(event_frame.tail(12)[keep])

    def ribbon_market(label: str, ticker: str, source: str = "Yahoo Finance") -> dict[str, Any]:
        entry = market_context.get(ticker, {})
        value = entry.get("adjusted_close")
        change = entry.get("return_1d")
        return {
            "label": label,
            "value": "N/A" if value is None else f"{float(value):,.2f}",
            "change": _format_change(change),
            "tone": "up" if change is not None and change >= 0 else "down",
            "source": source,
            "series": ticker,
            "as_of": entry.get("date"),
        }

    latest_event = events[-1] if events else None
    ribbon = [
        ribbon_market("SPY", "SPY"),
        ribbon_market("QQQ", "QQQ"),
        ribbon_market("IWM", "IWM"),
        ribbon_market("VIX", "^VIX"),
        {
            "label": "10Y",
            "value": "N/A" if ten_year is None else f"{ten_year:.2f}%",
            "change": "H.15 · availability-safe" if ten_year is not None else "Macro feed missing",
            "tone": "context",
            "source": "Federal Reserve H.15"
            if ten_year_record is None
            else ten_year_record["source"],
            "series": "treasury_10y",
            "as_of": None if ten_year_record is None else str(ten_year_record["date"])[:10],
        },
        {
            "label": "CURVE",
            "value": "N/A" if curve is None else f"{curve * 100:+.0f} bp",
            "change": "2s10s",
            "tone": "context",
            "source": "Derived from availability-safe H.15 observations",
            "series": "treasury_10y - treasury_2y",
            "as_of": None if ten_year_record is None else str(ten_year_record["date"])[:10],
        },
        {
            "label": "BREADTH",
            "value": "N/A" if breadth is None else f"{breadth:.1f}%",
            "change": f"{advancing} / {len(latest_day)}",
            "tone": "up" if breadth is not None and breadth >= 50 else "down",
            "source": "Derived from stock panel",
            "series": "positive 1d return share",
            "as_of": as_of.isoformat(),
        },
        {
            "label": "DISPERSION",
            "value": "N/A" if dispersion is None else f"{dispersion:.2f}%",
            "change": "cross-section std",
            "tone": "event",
            "source": "Derived from stock panel",
            "series": "1d return standard deviation",
            "as_of": as_of.isoformat(),
        },
        {
            "label": "CREDIT",
            "value": "N/A" if credit_proxy is None else f"{credit_proxy:+.2f} pp",
            "change": "HYG - LQD · 20d",
            "tone": "event",
            "source": "Derived from Yahoo prototype feed",
            "series": "HYG return minus LQD return",
            "as_of": as_of.isoformat(),
        },
        {
            "label": "EVENT",
            "value": "NONE" if latest_event is None else "FOMC",
            "change": "No prior event"
            if latest_event is None
            else str(latest_event["event_date"])[:10],
            "tone": "event",
            "source": "SF Fed USMPD",
            "series": "Monetary Events",
            "as_of": None if latest_event is None else str(latest_event["event_date"])[:10],
        },
    ]

    inputs = [
        path
        for path in (universe_path, stock_path, market_path, event_path, macro_path)
        if path.exists()
    ]
    input_hashes = (
        {str(path.relative_to(settings.project_root)): sha256_file(path) for path in inputs}
        if include_input_hashes
        else {}
    )
    active_checkpoint = settings.checkpoint_dir / "active" / "manifest.json"
    prediction = {
        "status": "not_available",
        "reason": "No active trained checkpoint is registered",
    }
    if active_checkpoint.exists():
        prediction = {
            "status": "checkpoint_present_inference_not_connected",
            "reason": (
                "Checkpoint manifest exists, but no validated inference adapter is registered"
            ),
            "checkpoint": read_json(active_checkpoint, {}),
        }

    snapshot = {
        "schema_version": 1,
        "as_of": as_of.isoformat(),
        "generated_at": utc_now_iso(),
        "data_mode": "prototype_current_constituent_panel",
        "truth_note": (
            "Current S&P 500 membership and free-feed prices are suitable for the "
            "dashboard prototype, not final survivorship-safe research claims."
        ),
        "coverage": {
            "universe_entities": int(universe["ticker"].nunique()),
            "price_entities": audit["price_entities"],
            "fresh_entities": audit["fresh_entities"],
            "directional_entities": int(len(latest_day)),
            "advancing": advancing,
            "declining": declining,
        },
        "availability_policy": {
            "pre_price_history": "absent_not_zero_filled",
            "first_price_field": "first_price_in_panel",
            "decision_cutoff": decision_cutoff.isoformat(),
            "macro_join": "latest observation with available_at <= decision_cutoff",
            "membership": (
                "current snapshot only; point-in-time membership mask required before training"
            ),
        },
        "history": audit,
        "ribbon": ribbon,
        "market_context": market_context,
        "macro_context": macro_context,
        "events": events,
        "stocks": _records(latest),
        "prediction": prediction,
        "input_hashes": input_hashes,
    }
    if persist:
        stock_snapshot_path = settings.processed_dir / "features" / "stock_snapshot_latest.parquet"
        write_parquet_atomic(latest, stock_snapshot_path)
        dated_path = settings.snapshot_dir / as_of.isoformat() / "market_state.json"
        latest_path = settings.snapshot_dir / "latest.json"
        write_json_atomic(dated_path, snapshot)
        write_json_atomic(latest_path, snapshot)
        snapshot["snapshot_path"] = str(dated_path)
        snapshot["latest_path"] = str(latest_path)
        snapshot["stock_snapshot_path"] = str(stock_snapshot_path)
    return snapshot
