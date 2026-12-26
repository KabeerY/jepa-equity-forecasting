"""Acquire the public WIKI mirror and inspect roster histories, without training."""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main() -> None:
    project = Path(__file__).resolve().parents[2]
    config = json.loads(
        (project / "config/modeling/response_v2/wiki_archive.json").read_text()
    )
    raw = project / "data/raw/response_v2/wiki_archive"
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "quandl_wiki_prices.zip"
    manifest_path = raw / "retrieval_manifest.json"
    url = config["archive_url"]
    if archive.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["sha256"] != sha256(archive):
            raise ValueError("Existing WIKI archive differs from its manifest")
    else:
        temporary = archive.with_suffix(".part")
        with (
            urllib.request.urlopen(url, timeout=30) as response,
            temporary.open("wb") as target,
        ):
            for block in iter(lambda: response.read(4 * 1024 * 1024), b""):
                target.write(block)
        if not zipfile.is_zipfile(temporary):
            raise ValueError("Public mirror did not return a ZIP archive")
        manifest = {
            "url": url,
            "dataset_card": "https://www.kaggle.com/datasets/marketneutral/quandl-wiki-prices-us-equites",
            "file": archive.name,
            "bytes": temporary.stat().st_size,
            "sha256": sha256(temporary),
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "use": "Private source and coverage audit; no training entitlement inferred",
        }
        temporary.rename(archive)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if manifest["sha256"] != config["archive_sha256"]:
        raise ValueError("WIKI mirror differs from the pinned source version")
    notice = raw / "original_publisher_notice.html"
    if not notice.exists():
        with urllib.request.urlopen(
            config["publisher_notice_url"], timeout=20
        ) as response:
            notice.write_bytes(response.read())
    if sha256(notice) != config["publisher_notice_sha256"]:
        raise ValueError("Original publisher notice differs from the pinned source")
    rights_evidence = {
        "publisher": "Quandl WIKI",
        "source_url": config["publisher_notice_url"],
        "sha256": sha256(notice),
        "publisher_declared_public_domain": True,
        "scope": "Publisher permits copying, redistribution and inclusion in commercial/noncommercial products",
        "quality_boundary": "Use notice does not verify mirror quality, clocks or security/action lineage",
    }
    output = project / "artifacts/research/response_v2/e0_2026-11-11"
    roster = json.loads((output / "roster.json").read_text())
    symbols = {
        row["candidate_ticker_not_verified"]
        for row in roster
        if row["status"] != "excluded"
    }
    # Lookup candidates only; lineage must be independently proven before any join.
    symbols.update({"GHC", "GL", "BNY", "FWONA", "FWONK"})
    selected = []
    total = 0
    with zipfile.ZipFile(archive) as zipped:
        members = [name for name in zipped.namelist() if name.endswith(".csv")]
        if members != ["WIKI_PRICES.csv"]:
            raise ValueError("Unexpected WIKI archive contents")
        with zipped.open(members[0]) as source:
            for chunk in pd.read_csv(source, chunksize=200_000):
                total += len(chunk)
                # The archive ends in 2018; this also prevents admitting any later rows.
                mask = (
                    chunk.ticker.isin(symbols)
                    & (chunk.date >= "2010-01-01")
                    & (chunk.date < "2019-01-01")
                )
                selected.append(chunk.loc[mask].copy())
    panel = pd.concat(selected, ignore_index=True).sort_values(["ticker", "date"])
    panel_path = raw / "candidate_histories_2010_2018_audit_only.parquet"
    panel.to_parquet(panel_path, index=False)
    histories = []
    for ticker, group in panel.groupby("ticker"):
        histories.append(
            {
                "ticker_not_verified_security_identity": ticker,
                "rows": len(group),
                "first_date": group.date.min(),
                "last_date": group.date.max(),
                "duplicate_dates": int(group.date.duplicated().sum()),
                "split_event_rows": int((group.split_ratio != 1).sum()),
                "ordinary_or_special_dividend_classification": "not independently verified",
            }
        )
    report = {
        "scope": "WIKI mirror acquisition and coverage audit, not a qualified financial dataset",
        "archive": manifest,
        "publisher_rights_evidence": rights_evidence,
        "source_rows_scanned": total,
        "local_panel_sha256": sha256(panel_path),
        "candidate_rows": len(panel),
        "columns": list(panel),
        "histories": histories,
        "missing_old_symbol_names": sorted(symbols - set(panel.ticker)),
        "candidate_aliases_not_verified_lineage": config[
            "candidate_aliases_not_verified_lineage"
        ],
        "post_exit_rows_not_valid_original_security_history": {
            ticker: {
                "verified_exit_date": event["date"],
                "rows_strictly_after_exit": int(
                    ((panel.ticker == ticker) & (panel.date > event["date"])).sum()
                ),
                "source": event["source"],
                "never_used_as_continuing_security_labels": True,
            }
            for ticker, event in config["audited_exit_boundaries"].items()
        },
        "sample_cash_exit_reconciliation_not_training_label": {
            "ticker": "PCP",
            "date": "2016-01-29",
            "last_vendor_quote": float(
                panel.loc[
                    (panel.ticker == "PCP") & (panel.date == "2016-01-29"), "close"
                ].iloc[0]
            ),
            "primary_source_cash_consideration": 235.0,
            "source": config["audited_exit_boundaries"]["PCP"]["source"],
            "reason": "Final exchange quote and actual terminal proceeds are different fields",
        },
        "financial_training_permitted_by_this_report": False,
        "unresolved": [
            "Cross-check mirror values against independent dated quotes/actions",
            "Verify formation CUSIP/class to historical provider symbol intervals",
            "Verify raw quote basis and split/dividend/special-action semantics",
            "Reconcile complete active-session coverage and exit/successor consideration",
            "Archive ends in 2018; later evaluation history remains a separate source audit",
        ],
    }
    (output / "wiki_archive_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "source_rows_scanned",
                    "candidate_rows",
                    "histories",
                    "missing_old_symbol_names",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
