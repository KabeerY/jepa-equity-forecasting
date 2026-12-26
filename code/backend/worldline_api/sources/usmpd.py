from __future__ import annotations

import re
from datetime import UTC, date, datetime
from io import BytesIO

import pandas as pd

from worldline_api.http_client import RespectfulHttpClient
from worldline_api.settings import Settings
from worldline_api.sources.base import AdapterResult, ProgressCallback, noop_progress
from worldline_api.storage import sha256_file, write_bytes_atomic, write_parquet_atomic

SOURCE_URL = "https://www.frbsf.org/wp-content/uploads/USMPD.xlsx"
SOURCE_SHEET = "Monetary Events"


def _snake(value: object) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip()).strip("_")
    return text.lower()


class UsmpdAdapter:
    """Ingest the SF Fed monetary-policy event-study workbook."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def ingest(
        self,
        *,
        as_of: date,
        force: bool = False,
        progress: ProgressCallback = noop_progress,
    ) -> AdapterResult:
        retrieved_at = datetime.now(UTC)
        raw_path = (
            self.settings.raw_dir
            / "events"
            / "usmpd"
            / f"USMPD_{retrieved_at.date().isoformat()}.xlsx"
        )
        output_path = self.settings.processed_dir / "events" / "usmpd.parquet"

        progress("usmpd", 0, 2, "Checking official SF Fed workbook")
        status = "cached"
        if not raw_path.exists() or force:
            with RespectfulHttpClient(
                user_agent="WORLDLINE academic research dashboard/0.1",
                timeout_seconds=self.settings.request_timeout_seconds,
                attempts=self.settings.request_attempts,
            ) as client:
                response = client.get(SOURCE_URL)
            write_bytes_atomic(raw_path, response.content)
            status = "downloaded"

        progress("usmpd", 1, 2, "Parsing monetary-event timestamps and surprises")
        frame = pd.read_excel(BytesIO(raw_path.read_bytes()), sheet_name=SOURCE_SHEET)
        frame.columns = [_snake(column) for column in frame.columns]
        required = {"date", "date_time"}
        missing = required.difference(frame.columns)
        if missing:
            raise RuntimeError(f"USMPD workbook missing columns: {sorted(missing)}")

        frame = frame.rename(columns={"date": "event_date", "date_time": "event_time_et"})
        frame["event_date"] = pd.to_datetime(frame["event_date"], errors="coerce")
        frame["event_time_et"] = pd.to_datetime(frame["event_time_et"], errors="coerce")
        frame = frame[
            frame["event_date"].between(
                pd.Timestamp(self.settings.data_start), pd.Timestamp(as_of), inclusive="both"
            )
        ].copy()
        if frame.empty:
            raise RuntimeError("USMPD produced no events in the configured date window")

        localized = frame["event_time_et"].dt.tz_localize(
            "America/New_York", ambiguous="NaT", nonexistent="shift_forward"
        )
        frame["event_time_utc"] = localized.dt.tz_convert("UTC")
        frame["event_family"] = "FOMC monetary communication"
        frame["source_sheet"] = SOURCE_SHEET
        frame["source_url"] = SOURCE_URL
        frame["retrieved_at"] = retrieved_at
        frame = frame.sort_values(["event_time_et", "event_date"]).reset_index(drop=True)
        write_parquet_atomic(frame, output_path)

        progress("usmpd", 2, 2, "Complete")
        return AdapterResult(
            source="usmpd",
            status=status,
            rows=len(frame),
            path=output_path,
            details={
                "source_url": SOURCE_URL,
                "source_sheet": SOURCE_SHEET,
                "raw_sha256": sha256_file(raw_path),
                "start": self.settings.data_start.isoformat(),
                "as_of": as_of.isoformat(),
                "latest_event": frame["event_date"].max().date().isoformat(),
                "retrieved_at": retrieved_at.isoformat(),
            },
        )
