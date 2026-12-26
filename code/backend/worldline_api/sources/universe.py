from __future__ import annotations

from datetime import UTC, datetime
from io import StringIO

import pandas as pd

from worldline_api.http_client import RespectfulHttpClient
from worldline_api.settings import Settings
from worldline_api.sources.base import AdapterResult
from worldline_api.storage import sha256_file, write_parquet_atomic

SOURCE_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def _normalise_symbol(symbol: str) -> str:
    return symbol.strip().replace(".", "-")


class Sp500UniverseAdapter:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def ingest(self, *, force: bool = False) -> AdapterResult:
        retrieved_at = datetime.now(UTC)
        snapshot_path = (
            self.settings.raw_dir / "universe" / f"sp500_{retrieved_at.date().isoformat()}.parquet"
        )
        latest_path = self.settings.processed_dir / "universe_current.parquet"
        if snapshot_path.exists() and not force:
            frame = pd.read_parquet(snapshot_path)
            write_parquet_atomic(frame, latest_path)
            return AdapterResult(
                source="sp500_universe",
                status="cached",
                rows=len(frame),
                path=latest_path,
                details={"retrieved_at": retrieved_at.isoformat()},
            )

        with RespectfulHttpClient(
            user_agent="WORLDLINE academic research dashboard/0.1",
            timeout_seconds=self.settings.request_timeout_seconds,
            attempts=self.settings.request_attempts,
        ) as client:
            response = client.get(SOURCE_URL)

        tables = pd.read_html(StringIO(response.text), match="Symbol")
        if not tables:
            raise RuntimeError("S&P 500 universe table was not found")
        frame = tables[0].rename(
            columns={
                "Symbol": "ticker",
                "Security": "company",
                "GICS Sector": "sector",
                "GICS Sub-Industry": "sub_industry",
                "Headquarters Location": "headquarters",
                "Date added": "date_added",
                "CIK": "cik",
                "Founded": "founded",
            }
        )
        required = {"ticker", "company", "sector", "sub_industry", "cik"}
        missing = required.difference(frame.columns)
        if missing:
            raise RuntimeError(f"universe table missing columns: {sorted(missing)}")

        frame["source_ticker"] = frame["ticker"].astype(str).str.strip()
        frame["ticker"] = frame["source_ticker"].map(_normalise_symbol)
        frame["cik"] = frame["cik"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(10)
        frame["date_added"] = pd.to_datetime(frame.get("date_added"), errors="coerce")
        frame["retrieved_at"] = retrieved_at
        frame["membership_status"] = "current_snapshot"
        frame = frame.sort_values("ticker").reset_index(drop=True)
        if not 490 <= len(frame) <= 520:
            raise RuntimeError(f"unexpected current S&P 500 row count: {len(frame)}")

        write_parquet_atomic(frame, snapshot_path)
        write_parquet_atomic(frame, latest_path)
        return AdapterResult(
            source="sp500_universe",
            status="downloaded",
            rows=len(frame),
            path=latest_path,
            details={
                "source_url": SOURCE_URL,
                "retrieved_at": retrieved_at.isoformat(),
                "sha256": sha256_file(snapshot_path),
                "historical_membership": False,
            },
        )
