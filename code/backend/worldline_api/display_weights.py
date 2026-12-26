"""Dated display ordering only; these holdings never enter model inputs or fitting.

Refresh explicitly with ``python -m worldline_api.display_weights``. Requests
read the local cache, so opening a stock table never needs an external request.
"""
from __future__ import annotations

import math
import re
from datetime import UTC, date, datetime
from io import BytesIO
from pathlib import Path

from openpyxl import load_workbook

from worldline_api.http_client import RespectfulHttpClient
from worldline_api.settings import Settings, get_settings
from worldline_api.storage import (
    read_json,
    sha256_file,
    write_bytes_atomic,
    write_json_atomic,
)

SOURCE_URL = "https://www.ssga.com/us/en/intermediary/etfs/state-street-spdr-sp-500-etf-trust-spy"
DOWNLOAD_URL = "https://www.ssga.com/library-content/products/fund-data/etfs/us/holdings-daily-us-en-spy.xlsx"


def cache_path(settings: Settings) -> Path:
    return settings.processed_dir / "display" / "sp500_weights.json"


def parse_holdings(payload: bytes, *, today: date) -> dict:
    workbook = load_workbook(BytesIO(payload), read_only=True, data_only=True)
    try:
        rows = list(workbook.active.values)
    finally:
        workbook.close()
    if not any(row[0] == "Ticker Symbol:" and row[1] == "SPY" for row in rows[:10]):
        raise ValueError("The holdings file does not identify SPY")
    dated = next((row[1] for row in rows[:10] if row[0] == "Holdings:"), None)
    match = re.fullmatch(r"As of (\d{2}-[A-Za-z]{3}-\d{4})", str(dated))
    if not match:
        raise ValueError("The holdings observation date is missing")
    as_of = datetime.strptime(match.group(1), "%d-%b-%Y").date()
    if as_of > today:
        raise ValueError("The holdings observation date is in the future")
    header = next((i for i, row in enumerate(rows) if row[:5] == ("Name", "Ticker", "Identifier", "SEDOL", "Weight")), None)
    if header is None:
        raise ValueError("The holdings columns have changed")
    items = []
    seen = set()
    for row in rows[header + 1:]:
        name, symbol, _, _, percentage = row[:5]
        ticker = str(symbol).strip().upper().replace(".", "-")
        # Discard cash, disclaimer rows and non-tradable corporate-action codes.
        if not re.fullmatch(r"[A-Z][A-Z0-9-]{0,11}", ticker) or ticker == "USD":
            continue
        if not isinstance(percentage, (int, float)) or isinstance(percentage, bool):
            continue
        if not math.isfinite(percentage) or not 0 < percentage < 100:
            raise ValueError("A holding has an invalid weight")
        if ticker in seen:
            raise ValueError("Duplicate normalized holding ticker")
        seen.add(ticker)
        items.append({"ticker": ticker, "name": str(name), "weight": percentage / 100})
    total = sum(item["weight"] for item in items)
    if not 490 <= len(items) <= 520 or not 0.98 <= total <= 1.001:
        raise ValueError("The file does not contain a complete, plausible equity portfolio")
    items.sort(key=lambda item: (-item["weight"], item["ticker"]))
    for rank, item in enumerate(items, start=1):
        item["rank"] = rank
    return {
        "schema_version": 1,
        "available": True,
        "as_of": as_of.isoformat(),
        "basis": "SPY holdings proxy for S&P 500 constituent weights",
        "source_name": "State Street Investment Management",
        "source_url": SOURCE_URL,
        "download_url": DOWNLOAD_URL,
        "display_only": True,
        "historical_weights": False,
        "equity_weight_sum": total,
        "items": items,
    }


def load_display_weights(settings: Settings) -> dict:
    try:
        data = read_json(cache_path(settings))
        if not data or data.get("schema_version") != 1 or not data.get("display_only"):
            raise ValueError("No qualified display weights")
        if date.fromisoformat(data["as_of"]) > datetime.now(UTC).date():
            raise ValueError("Future display weights")
        items = data["items"]
        if not 490 <= len(items) <= 520 or any(
            not math.isfinite(item["weight"]) or not 0 < item["weight"] < 1
            for item in items
        ):
            raise ValueError("Invalid cached display weights")
        return data
    except (OSError, ValueError, KeyError, TypeError):
        return {"available": False, "display_only": True, "items": [], "as_of": None}


def refresh_display_weights(settings: Settings) -> dict:
    retrieved_at = datetime.now(UTC)
    with RespectfulHttpClient(
        user_agent="Academic stock dashboard/0.1",
        timeout_seconds=settings.request_timeout_seconds,
        attempts=settings.request_attempts,
    ) as client:
        response = client.get(DOWNLOAD_URL)
    data = parse_holdings(response.content, today=retrieved_at.date())
    raw = settings.raw_dir / "display_weights" / f"spy_{retrieved_at.strftime('%Y%m%dT%H%M%SZ')}.xlsx"
    write_bytes_atomic(raw, response.content)
    data.update(retrieved_at=retrieved_at.isoformat(), raw_sha256=sha256_file(raw))
    write_json_atomic(cache_path(settings), data)
    write_json_atomic(
        settings.manifest_dir / "display_weights" / f"spy_{retrieved_at.strftime('%Y%m%dT%H%M%SZ')}.json",
        {key: value for key, value in data.items() if key != "items"} | {"raw_path": str(raw), "rows": len(data["items"])},
    )
    return data


if __name__ == "__main__":
    result = refresh_display_weights(get_settings())
    print(f"Saved {len(result['items'])} SPY equity weights as of {result['as_of']}")
