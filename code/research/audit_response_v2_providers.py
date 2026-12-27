"""Inspect public symbol metadata only; no account, API key or price collection."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    project = Path(__file__).resolve().parents[2]
    raw = project / "data/raw/response_v2/provider_metadata"
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / "tiingo_supported_tickers_2026-11-11.zip"
    url = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
    if not path.exists():
        with urllib.request.urlopen(url, timeout=20) as response:
            path.write_bytes(response.read())
    body = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        with archive.open(archive.namelist()[0]) as source:
            records = list(
                csv.DictReader(io.TextIOWrapper(source, encoding="utf-8-sig"))
            )
    output = project / "artifacts/research/response_v2/e0_2026-11-11"
    roster = json.loads((output / "roster.json").read_text())
    result = []
    for row in roster:
        if row["status"] == "excluded" or row["cache_available"]:
            continue
        ticker = row["candidate_ticker_not_verified"]
        candidates = [
            record
            for record in records
            if re.fullmatch(re.escape(ticker) + r"([_-]?\d+)?", record["ticker"])
        ]
        result.append(
            {
                "security_id": row["security_id"],
                "issuer_name": row["issuer_name"],
                "old_ticker_hint": ticker,
                "provider_metadata_candidates": candidates,
                "actual_price_history_verified": False,
                "formation_identity_verified": False,
            }
        )
    report = {
        "scope": "Public instrument metadata; not price coverage or entitlement verification",
        "url": url,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "raw_source_sha256": hashlib.sha256(body).hexdigest(),
        "rows": len(records),
        "unmatched_original_candidates": result,
        "findings": [
            "USG appears as both an old stock and a later ETF; never merge by ticker alone",
            "DTV has suffix variants; the exact DTV row begins after the original merger",
            "PCP and MEG exact-symbol rows do not establish formation-date history",
        ],
        "other_sources_checked": [
            {
                "source": "Sharadar SEP",
                "url": "https://data.nasdaq.com/databases/SEP/documentation?anchor=sample-data",
                "finding": "Full history requires provider access; public sample is only Sep-Dec 2018",
            },
            {
                "source": "Kaggle Huge Stock Market Dataset",
                "url": "https://www.kaggle.com/borismarjanovic/price-volume-data-for-all-us-stocks-etfs/",
                "finding": "CC0 card; ends Nov 2017 and prices include dividend/split adjustments; not a drop-in for the original contract",
            },
        ],
        "financial_training_permitted_by_this_report": False,
        "owner_decision": "Wait for the original historical data gate; no survivor-cache pilot",
    }
    (output / "provider_coverage_audit.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "provider_master_rows": len(records),
                "unmatched_candidates": len(result),
                "raw_source_sha256": report["raw_source_sha256"],
                "price_histories_verified": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
