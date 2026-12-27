"""Inspect a CC0-labelled public archive's inventory; price identity stays unverified."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-candidates", action="store_true")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    raw = project / "data/raw/response_v2/archive_candidates"
    raw.mkdir(parents=True, exist_ok=True)
    output = project / "artifacts/research/response_v2/e0_2026-11-11"
    roster = json.loads((output / "roster.json").read_text())
    wanted = {
        row["candidate_ticker_not_verified"].lower()
        for row in roster
        if not row["cache_available"] and row["status"] != "excluded"
    }
    inventory, page_hashes, token = [], [], ""
    list_url = "https://www.kaggle.com/api/v1/datasets/list/borismarjanovic/price-volume-data-for-all-us-stocks-etfs"
    complete = False
    for page in range(100):
        path = raw / f"stooq_inventory_page_{page:03d}.json"
        if not path.exists():
            params = {"pageSize": 200}
            if token:
                params["pageToken"] = token
            request = list_url + "?" + urllib.parse.urlencode(params)
            with urllib.request.urlopen(request, timeout=20) as response:
                path.write_bytes(response.read())
            time.sleep(0.3)
        body = path.read_bytes()
        data = json.loads(body)
        if data.get("hasErrorMessage"):
            raise ValueError("Public archive returned an inventory error")
        inventory.extend(data["datasetFiles"])
        page_hashes.append(hashlib.sha256(body).hexdigest())
        token = data.get("nextPageToken")
        if not data.get("hasNextPageToken") or not token:
            complete = True
            break
    matches = [
        row
        for row in inventory
        if Path(row["name"]).name.lower().removesuffix(".us.txt") in wanted
    ]
    inspected = []
    for row in matches if args.inspect_candidates else []:
        name = row["name"]
        if not name.startswith("Data/Stocks/"):
            continue  # Archive also has a second directory with matching basenames.
        local = raw / "candidate_prices" / Path(name).name
        local.parent.mkdir(exist_ok=True)
        url = (
            "https://www.kaggle.com/api/v1/datasets/download/borismarjanovic/"
            "price-volume-data-for-all-us-stocks-etfs/"
            + urllib.parse.quote(name, safe="")
        )
        if not local.exists():
            with urllib.request.urlopen(url, timeout=20) as response:
                local.write_bytes(response.read())
            time.sleep(0.3)
        body = local.read_bytes()
        bars = list(csv.DictReader(io.StringIO(body.decode("utf-8-sig"))))
        dates = [bar["Date"] for bar in bars]
        inspected.append(
            {
                "file": name,
                "url": url,
                "sha256": hashlib.sha256(body).hexdigest(),
                "bytes": len(body),
                "rows": len(bars),
                "first_date": min(dates) if dates else None,
                "last_date": max(dates) if dates else None,
                "columns": list(bars[0]) if bars else [],
                "formation_security_identity_verified": False,
                "price_and_action_basis_verified": False,
            }
        )
    report = {
        "source": "Kaggle Huge Stock Market Dataset (Stooq-derived)",
        "dataset_card": "https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs",
        "inventory_endpoint": list_url,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "pages": len(page_hashes),
        "files_listed": len(inventory),
        "all_pages_retrieved": complete,
        "inventory_page_sha256": page_hashes,
        "candidate_symbols": sorted(wanted),
        "candidate_file_matches_not_identity_proof": matches,
        "inspected_candidate_histories_not_training_inputs": inspected,
        "unmatched_old_symbol_file_names": sorted(
            wanted
            - {
                Path(row["name"]).name.lower().removesuffix(".us.txt")
                for row in matches
            }
        ),
        "limitations": [
            "Dataset card ends November 10, 2017; no 2019-2020 evaluation history",
            "Card describes dividend- and split-adjusted prices; no separate action ledger",
            "A matching file name does not establish the original CUSIP/share class",
            "CC0 dataset label does not independently verify upstream redistribution rights",
            "A missing old symbol file does not rule out a renamed instrument",
        ],
        "financial_training_permitted_by_this_report": False,
    }
    (output / "public_archive_audit.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "files_listed": len(inventory),
                "complete": complete,
                "candidate_file_names": [row["name"] for row in matches],
                "unmatched_old_symbol_file_names": report[
                    "unmatched_old_symbol_file_names"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
