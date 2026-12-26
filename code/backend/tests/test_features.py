import numpy as np
import pandas as pd

from worldline_api.features.builder import (
    _latest_complete_session,
    _split_labels,
    _validate_matrix,
)
from worldline_api.features.context import _event_frame, _join_macro
from worldline_api.features.normalization import normalize_features
from worldline_api.features.stock import build_stock_features
from worldline_api.features.types import FeatureSpec

STOCK_CONFIG = {
    "return_horizons": [1, 5, 20, 60, 126, 252],
    "volatility_windows": [10, 20, 60],
    "drawdown_windows": [20, 60, 252],
    "beta_window": 60,
    "beta_min_periods": 30,
    "liquidity_window": 20,
    "fundamentals_available_lag_calendar_days": 1,
}


def test_latest_complete_session_ignores_one_ticker_partial_tail() -> None:
    frame = pd.DataFrame(
        {
            "date": ["2026-08-27"] * 3 + ["2026-08-28"],
            "ticker": ["AAA", "BBB", "CCC", "AAA"],
        }
    )
    latest, audit = _latest_complete_session(
        frame,
        universe_size=3,
        minimum_fraction=0.95,
    )

    assert latest.isoformat() == "2026-08-27"
    assert audit["trailing_partial_date_excluded"] is True


def test_split_boundaries_are_chronological_and_non_overlapping() -> None:
    dates = pd.Series(
        pd.to_datetime(["2009-12-31", "2010-01-01", "2021-12-31", "2022-01-01", "2024-01-01"])
    )
    labels = _split_labels(
        dates,
        {
            "warmup": {"start": "2009-01-01", "end": "2009-12-31"},
            "train": {"start": "2010-01-01", "end": "2021-12-31"},
            "validation": {"start": "2022-01-01", "end": "2023-12-31"},
            "test": {"start": "2024-01-01", "end": "latest_complete_stock_session"},
        },
    )

    assert labels.tolist() == ["warmup", "train", "train", "validation", "test"]


def _price_rows(
    ticker: str,
    dates: pd.DatetimeIndex,
    *,
    offset: float = 0.0,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, session in enumerate(dates):
        adjusted = 100.0 + offset + index * 0.25
        rows.append(
            {
                "date": session,
                "ticker": ticker,
                "open": adjusted - 0.2,
                "high": adjusted + 0.8,
                "low": adjusted - 0.8,
                "close": adjusted,
                "adj_close": adjusted,
                "volume": 1_000_000.0 + index * 100,
                "dividends": 0.0,
                "stock_splits": 0.0,
            }
        )
    return rows


def test_train_only_normalization_and_explicit_missing_mask() -> None:
    frame = pd.DataFrame(
        {
            "value": [1.0, 2.0, 3.0, 1_000_000.0, np.nan],
            "event_present": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    spec = FeatureSpec(
        name="value",
        family="test",
        source_group="stock_state",
        units="unit",
        formula="test",
        availability="test",
    )
    result = normalize_features(
        frame,
        [spec],
        train_rows=pd.Series([True, True, True, False, False]),
        clip=10.0,
    )

    assert result.statistics["value"]["center"] == 2.0
    assert result.statistics["value"]["train_max"] == 3.0
    assert result.missing["value"].tolist() == [False, False, False, False, True]
    assert result.values.iloc[-1]["value"] == 0.0
    assert result.values.iloc[3]["value"] == 10.0


def test_event_features_keep_non_event_as_structural_zero() -> None:
    frame = pd.DataFrame(
        {
            "event_impulse": [0.0, 2.0, 0.0, 4.0],
            "event_present": [0.0, 1.0, 0.0, 1.0],
        }
    )
    spec = FeatureSpec(
        name="event_impulse",
        family="event_impulse",
        source_group="event_impulse",
        units="unit",
        formula="test",
        availability="after event",
        fit_population="event_rows",
    )
    result = normalize_features(
        frame,
        [spec],
        train_rows=pd.Series(True, index=frame.index),
        event_rows=frame["event_present"].eq(1),
        clip=10.0,
    )

    assert result.values.loc[[0, 2], "event_impulse"].eq(0.0).all()
    assert result.statistics["event_impulse"]["train_observations"] == 2


def test_stock_features_are_trailing_only_and_do_not_materialize_pre_history() -> None:
    dates = pd.bdate_range("2020-01-02", periods=300)
    aaa = _price_rows("AAA", dates)
    bbb = _price_rows("BBB", dates[100:], offset=20.0)
    prices = pd.DataFrame([*aaa, *bbb])
    market = pd.DataFrame(_price_rows("SPY", dates, offset=50.0))
    universe = pd.DataFrame(
        [
            {"ticker": "AAA", "cik": "0000000001"},
            {"ticker": "BBB", "cik": "0000000002"},
        ]
    )
    first = build_stock_features(
        prices,
        market,
        pd.DataFrame(),
        universe,
        as_of=dates[-1].date(),
        config=STOCK_CONFIG,
    ).frame
    changed_prices = prices.copy()
    changed_prices.loc[changed_prices["date"] > dates[250], "adj_close"] *= 10
    changed_prices.loc[changed_prices["date"] > dates[250], "close"] *= 10
    second = build_stock_features(
        changed_prices,
        market,
        pd.DataFrame(),
        universe,
        as_of=dates[-1].date(),
        config=STOCK_CONFIG,
    ).frame

    cutoff = dates[240]
    columns = ["log_return_20d", "realized_volatility_20d", "drawdown_60d"]
    pd.testing.assert_frame_equal(
        first[first["date"] <= cutoff][["date", "ticker", *columns]].reset_index(drop=True),
        second[second["date"] <= cutoff][["date", "ticker", *columns]].reset_index(drop=True),
    )
    assert not ((first["ticker"] == "BBB") & (first["date"] < dates[100])).any()


def test_adjusted_price_basis_prevents_fake_split_return() -> None:
    dates = pd.bdate_range("2020-01-02", periods=40)
    rows = _price_rows("AAA", dates)
    split_index = 20
    for index in range(split_index, len(rows)):
        rows[index]["open"] = float(rows[index]["open"]) / 2
        rows[index]["high"] = float(rows[index]["high"]) / 2
        rows[index]["low"] = float(rows[index]["low"]) / 2
        rows[index]["close"] = float(rows[index]["close"]) / 2
    rows[split_index]["stock_splits"] = 2.0
    result = build_stock_features(
        pd.DataFrame(rows),
        pd.DataFrame(_price_rows("SPY", dates)),
        pd.DataFrame(),
        pd.DataFrame([{"ticker": "AAA", "cik": "0000000001"}]),
        as_of=dates[-1].date(),
        config=STOCK_CONFIG,
    ).frame
    split_row = result[result["date"] == dates[split_index]].iloc[0]

    assert abs(split_row["log_return_1d"]) < 0.01
    assert split_row["split_event_flag"] == 1.0


def test_matrix_validation_locks_feature_order_and_shape() -> None:
    specs = [
        FeatureSpec("a", "one", "stock_state", "unit", "a", "now"),
        FeatureSpec("b", "two", "stock_state", "unit", "b", "now"),
    ]
    identity = {
        "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
        "ticker": ["AAA", "AAA"],
        "split": ["train", "train"],
    }
    values = pd.DataFrame({**identity, "a": [1.0, 0.0], "b": [2.0, 3.0]})
    missing = pd.DataFrame({**identity, "a": [False, True], "b": [False, False]})
    audit = _validate_matrix(
        values,
        missing,
        identity_columns=["date", "ticker", "split"],
        specs=specs,
    )

    assert audit["rows"] == 2
    assert audit["features"] == 2
    assert audit["missing_cells"] == 1


def test_sec_fundamental_state_enters_after_conservative_filing_lag() -> None:
    dates = pd.bdate_range("2020-01-02", periods=20)
    prices = pd.DataFrame(_price_rows("AAA", dates))
    market = pd.DataFrame(_price_rows("SPY", dates))
    universe = pd.DataFrame([{"ticker": "AAA", "cik": "0000000001"}])
    filing_date = pd.Timestamp("2020-01-10")
    facts = pd.DataFrame(
        [
            {
                "ticker": "AAA",
                "cik": "0000000001",
                "concept": "Assets",
                "unit": "USD",
                "value": 1_000_000.0,
                "period_start": pd.NaT,
                "period_end": pd.Timestamp("2019-12-31"),
                "filed_at": filing_date,
                "accession": "filing-1",
                "fiscal_year": 2019,
                "fiscal_period": "FY",
                "form": "10-K",
                "frame": "CY2019Q4I",
            }
        ]
    )
    result = build_stock_features(
        prices,
        market,
        facts,
        universe,
        as_of=dates[-1].date(),
        config=STOCK_CONFIG,
    ).frame

    before = result[result["date"] == filing_date].iloc[0]
    first_session_after_lag = result[result["date"] > filing_date].iloc[0]
    assert pd.isna(before["fund_log_assets"])
    assert np.isfinite(first_session_after_lag["fund_log_assets"])
    assert first_session_after_lag["fund_update_flag"] == 1.0


def test_macro_and_event_inputs_obey_availability_cutoffs() -> None:
    sessions = pd.DatetimeIndex(["2026-01-05", "2026-01-06", "2026-01-07"])
    context = pd.DataFrame(
        {
            "decision_cutoff": pd.to_datetime(
                [
                    "2026-01-05T22:00:00Z",
                    "2026-01-06T22:00:00Z",
                    "2026-01-07T22:00:00Z",
                ],
                utc=True,
            )
        },
        index=sessions,
    )
    context.index.name = "date"
    macro = pd.DataFrame(
        [
            {
                "series_id": "rate",
                "date": "2026-01-02",
                "available_at": "2026-01-05T21:00:00Z",
                "value": 4.0,
            },
            {
                "series_id": "rate",
                "date": "2026-01-06",
                "available_at": "2026-01-06T23:00:00Z",
                "value": 99.0,
            },
        ]
    )
    values, _, available_at, _ = _join_macro(context, macro, "rate")
    assert values.tolist() == [4.0, 4.0, 99.0]
    assert available_at.le(context["decision_cutoff"]).all()

    events = pd.DataFrame(
        [
            {
                "event_time_utc": "2026-01-06T19:00:00Z",
                "unscheduled": 0,
                "pc": 0,
                "sep": 1,
                "mp1": 0.25,
            },
            {
                "event_time_utc": "2026-01-06T23:30:00Z",
                "unscheduled": 1,
                "pc": 0,
                "sep": 0,
                "mp1": -0.10,
            },
        ]
    )
    mapped, event_availability, audit = _event_frame(context, events, ["mp1"])
    assert mapped.loc[pd.Timestamp("2026-01-06"), "event_mp1"] == 0.25
    assert mapped.loc[pd.Timestamp("2026-01-07"), "event_mp1"] == -0.10
    assert (
        event_availability["event_available_at"]
        .dropna()
        .le(context.loc[event_availability["event_available_at"].notna(), "decision_cutoff"])
        .all()
    )
    assert audit["mapped_events"] == 2
