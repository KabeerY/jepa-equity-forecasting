import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from worldline_api.app import create_app
from worldline_api.settings import Settings
from worldline_api.snapshot import build_market_snapshot


def test_snapshot_builds_real_stock_metrics_without_checkpoint(tmp_path) -> None:
    settings = Settings(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        artifact_dir=tmp_path / "artifacts",
    )
    settings.ensure_directories()
    universe = pd.DataFrame(
        [
            {
                "ticker": "AAA",
                "company": "Alpha",
                "sector": "Technology",
                "sub_industry": "Software",
                "cik": "0000000001",
            },
            {
                "ticker": "BBB",
                "company": "Beta",
                "sector": "Financials",
                "sub_industry": "Banks",
                "cik": "0000000002",
            },
        ]
    )
    dates = pd.bdate_range("2025-01-02", periods=300)
    rows = []
    for ticker, offset in (("AAA", 0.0), ("BBB", 20.0)):
        for index, day in enumerate(dates):
            close = 100 + offset + index * (0.12 if ticker == "AAA" else 0.08)
            rows.append(
                {
                    "date": day,
                    "ticker": ticker,
                    "open": close - 0.2,
                    "high": close + 1,
                    "low": close - 1,
                    "close": close,
                    "adj_close": close,
                    "volume": 1_000_000 + index,
                    "dividends": 0,
                    "stock_splits": 0,
                }
            )
    market_rows = []
    for ticker, scale in (("SPY", 1.0), ("QQQ", 1.2), ("HYG", 0.4), ("LQD", 0.3)):
        for index, day in enumerate(dates):
            close = 100 + index * scale / 10
            market_rows.append(
                {
                    "date": day,
                    "ticker": ticker,
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                    "adj_close": close,
                    "volume": 1_000_000,
                    "dividends": 0,
                    "stock_splits": 0,
                }
            )
    (settings.processed_dir / "prices").mkdir(parents=True)
    universe.to_parquet(settings.processed_dir / "universe_current.parquet", index=False)
    pd.DataFrame(rows).to_parquet(
        settings.processed_dir / "prices" / "sp500_stocks.parquet", index=False
    )
    pd.DataFrame(market_rows).replace({np.nan: None}).to_parquet(
        settings.processed_dir / "prices" / "market_context.parquet", index=False
    )

    snapshot = build_market_snapshot(settings, as_of=dates[-1].date())

    assert snapshot["coverage"]["fresh_entities"] == 2
    assert len(snapshot["stocks"]) == 2
    assert snapshot["stocks"][0]["first_price_in_panel"] == dates[0].date().isoformat()
    assert snapshot["stocks"][0]["price_observations"] == 300
    assert snapshot["availability_policy"]["pre_price_history"] == "absent_not_zero_filled"
    assert snapshot["prediction"]["status"] == "not_available"
    assert (settings.snapshot_dir / "latest.json").exists()

    with TestClient(create_app(settings)) as client:
        response = client.get("/api/v1/stocks/AAA/history?limit=20")
        replay = client.get(
            f"/api/v1/snapshots/replay?as_of={dates[-40].date().isoformat()}"
        )
        event_response = client.get(
            f"/api/v1/events/{dates[150].date().isoformat()}/response"
        )
        health = client.get("/api/v1/health").json()
    assert response.status_code == 200
    assert response.json()["count"] == 20
    assert response.json()["last_date"] == dates[-1].date().isoformat()
    assert replay.status_code == 200
    assert replay.json()["requested_as_of"] == dates[-40].date().isoformat()
    assert replay.json()["as_of"] <= replay.json()["requested_as_of"]
    assert replay.json()["data_mode"] == "historical_replay_current_constituent_panel"
    replay_payload = replay.json()
    cutoff = replay_payload["as_of"]
    assert all(
        entry["date"][:10] <= cutoff
        for entry in replay_payload["market_context"].values()
    )
    assert all(
        metric["as_of"] is None or metric["as_of"][:10] <= cutoff
        for metric in replay_payload["ribbon"]
    )
    expected_spy_close = 100 + dates.get_loc(pd.Timestamp(cutoff)) / 10
    assert replay_payload["market_context"]["SPY"]["adjusted_close"] == expected_spy_close
    # Future changes in the stored market panel cannot alter an earlier replay.
    future_prices = pd.read_parquet(
        settings.processed_dir / "prices" / "market_context.parquet"
    )
    future_prices.loc[future_prices["date"] > pd.Timestamp(cutoff), "adj_close"] *= 10
    future_prices.to_parquet(
        settings.processed_dir / "prices" / "market_context.parquet", index=False
    )
    repeated = build_market_snapshot(
        settings, as_of=pd.Timestamp(cutoff).date(), persist=False, include_input_hashes=False
    )
    assert repeated["market_context"] == replay_payload["market_context"]
    assert repeated["ribbon"] == replay_payload["ribbon"]
    assert event_response.status_code == 200
    assert event_response.json()["mapped_session"] == dates[150].date().isoformat()
    assert len(event_response.json()["spy_cumulative_return"]) == 11
    assert event_response.json()["coverage"]["terminal_entities"] == 2
    assert health["credentials"]["macro_context"] == {
        "configured": True,
        "required": False,
        "impact": "No key: H.15/DBnomics, New York Fed, Treasury and OFR public feeds",
    }
