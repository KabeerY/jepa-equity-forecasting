"""Read-only evidence/coverage audit. Cache existence does not grant use rights."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .cohort import enumerate_13f
from .identity import apply_identity_evidence
from .windows import SessionClock


def file_hash(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def audit_sources(project: Path) -> dict:
    config = json.loads((project / "config/modeling/response_v2/e0.json").read_text())
    source = project / "data/raw/response_v2/roster_0000950123-13-009777/form13fInfoTable.xml"
    roster = enumerate_13f(source, config["accession"])
    filing_index = source.with_name("0000950123-13-009777-index.htm")
    index_text = filing_index.read_text()
    accepted = re.search(r'Accepted</div>\s*<div class="info">([^<]+)</div>', index_text)
    if accepted is None:
        raise ValueError("Original filing acceptance timestamp not found")
    filing_time = datetime.fromisoformat(accepted[1]).replace(tzinfo=ZoneInfo("America/New_York"))
    if filing_time != datetime.fromisoformat(config["filing_available_at"]):
        raise ValueError("Filing clock differs from the frozen proposal")
    cache = project / "data/processed/prices/sp500_stocks.parquet"
    # Explicit predicates prevent calibration-year arrays entering the new pipeline.
    dates = pd.read_parquet(
        cache,
        columns=["date", "ticker"],
        filters=[
            [("date", "<", pd.Timestamp("2021-01-01"))],
            [("date", ">=", pd.Timestamp("2022-01-01"))],
        ],
    )
    by_symbol = {
        symbol: set(group.date.dt.strftime("%Y-%m-%d")) for symbol, group in dates.groupby("ticker")
    }
    clock = SessionClock()
    first_session = clock.calendar.date_to_session(
        pd.Timestamp(filing_time.date() + timedelta(days=1)), direction="next"
    )
    if str(first_session.date()) != config["formation_session"]:
        raise ValueError("Cohort formation violates original filing availability")
    fit_sessions = clock.span(config["formation_session"], "2018-12-31")
    formation = config["formation_session"]
    master = pd.read_parquet(project / "data/processed/universe_current.parquet")
    identity_audit = apply_identity_evidence(
        roster, project, formation, dict(zip(master.ticker, master.cik, strict=True))
    )
    wiki = None
    wiki_symbols = set()
    wiki_config = json.loads(
        (project / "config/modeling/response_v2/wiki_archive.json").read_text()
    )
    wiki_raw = project / "data/raw/response_v2/wiki_archive"
    wiki_panel = wiki_raw / "candidate_histories_2010_2018_audit_only.parquet"
    if wiki_panel.exists():
        archive = wiki_raw / "quandl_wiki_prices.zip"
        notice = wiki_raw / "original_publisher_notice.html"
        if file_hash(archive) != wiki_config["archive_sha256"]:
            raise ValueError("WIKI archive does not match the pinned source")
        if file_hash(notice) != wiki_config["publisher_notice_sha256"]:
            raise ValueError("WIKI publisher notice does not match the pinned source")
        metadata = pd.read_parquet(wiki_panel, columns=["ticker", "date"])
        if not metadata.date.between("2010-01-01", "2018-12-31").all():
            raise ValueError("WIKI audit subset extends outside its declared vintage")
        wiki_symbols = set(metadata.ticker)
        wiki = {
            "scope": "Retrospective candidate history; security/action/clock qualification pending",
            "archive_sha256": wiki_config["archive_sha256"],
            "subset_sha256": file_hash(wiki_panel),
            "publisher_notice_url": wiki_config["publisher_notice_url"],
            "publisher_notice_sha256": wiki_config["publisher_notice_sha256"],
            "publisher_declared_public_domain": True,
            "candidate_history_rows": len(metadata),
            "candidate_symbols": sorted(wiki_symbols),
            "latest_candidate_date": metadata.date.max(),
        }
    required_dates = {}
    for date in fit_sessions:
        end = clock.shift(date, 21)
        if end <= "2018-12-31":
            required_dates[date] = set(clock.span(clock.shift(date, -126), end))
    for row in roster:
        original_hint = config["candidate_tickers"].get(row["cusip"])
        symbol = row.get("cache_lookup_ticker", original_hint)
        present = by_symbol.get(symbol, set())
        row["candidate_ticker_not_verified"] = original_hint
        row["cache_lookup_ticker"] = symbol
        wiki_hint = wiki_config["candidate_aliases_not_verified_lineage"].get(row["cusip"], {})
        wiki_symbol = (
            original_hint if original_hint in wiki_symbols else wiki_hint.get("archive_ticker")
        )
        row["wiki_candidate_ticker_not_verified_lineage"] = wiki_symbol
        row["wiki_candidate_history_found_not_qualified"] = wiki_symbol in wiki_symbols
        row["cache_dates_excluding_2021"] = len(present)
        row["cache_available"] = bool(present)
        row["expected_fit_sessions"] = len(fit_sessions)
        row["cached_fit_sessions"] = sum(date in present for date in fit_sessions)
        # Potential cases are only a technical audit, never permission to train.
        possible = [date for date, required in required_dates.items() if required <= present]
        row["potential_fit_dates_before_rights_identity_action_gates"] = len(possible)
        row["verified_train_dates"] = 0
        row["unresolved"] = (
            []
            if row["status"] == "excluded"
            else [
                "formation_identity_venue_domicile",
                "source_use_entitlement",
                "as_traded_quote_and_action_vintage",
                "complete_exit_and_successor_accounting",
            ]
        )
        if not present and row["status"] != "excluded":
            row["unresolved"].append("inactive_or_renamed_security_not_in_current_survivor_cache")

    split_rows = pd.read_parquet(
        cache,
        filters=[
            ("ticker", "==", "WMT"),
            ("date", ">=", pd.Timestamp("2024-02-22")),
            ("date", "<=", pd.Timestamp("2024-02-27")),
        ],
    ).sort_values("date")
    split_trace = json.loads(
        split_rows[["date", "close", "stock_splits"]].to_json(orient="records", date_format="iso")
    )
    rights = [
        {
            "source": "SEC original 13F",
            "role": "dated roster evidence",
            "local_audit": True,
            "forecast_prices": False,
            "source_hash": file_hash(source),
        },
        {
            "source": "existing Yahoo snapshot",
            "role": "coverage and unit audit only",
            "local_audit": True,
            "financial_training": False,
            "cloud_upload": False,
            "redistribution_or_live_display": False,
            "entitlement": "unverified",
            "reason": "No training/deployment entitlement or historical raw-quote vintage supplied",
        },
    ]
    if wiki is not None:
        rights.append(
            {
                "source": "Quandl WIKI frozen archive via public Kaggle mirror",
                "role": "Candidate historical raw quotes and actions, not joined to training",
                "local_audit": True,
                "publisher_declared_use_and_redistribution_allowed": True,
                "publisher_notice_url": wiki["publisher_notice_url"],
                "publisher_notice_sha256": wiki["publisher_notice_sha256"],
                "archive_sha256": wiki["archive_sha256"],
                "financial_training_enabled": False,
                "reason": (
                    "Dated use notice found; identity/action/clock qualification remains pending"
                ),
            }
        )
    return {
        "status": "issuer_E0_blocked_source_and_history_unqualified",
        "accession": config["accession"],
        "source_hash": file_hash(source),
        "source_rows": sum(len(r["source_rows"]) for r in roster),
        "distinct_securities": len(roster),
        "formation_session": formation,
        "filing_available_at_verified_from_original_index": filing_time.isoformat(),
        "filing_index_hash": file_hash(filing_index),
        "identity_evidence": identity_audit,
        "excluded_from_class_evidence": sum(
            r["status"] == "excluded"
            and r["reason"] in ("option_row", "depositary_receipt", "preferred_share")
            for r in roster
        ),
        "excluded_from_formation_evidence": sum(
            r["status"] == "excluded" and r.get("formation_evidence") is not None for r in roster
        ),
        "excluded_total": sum(r["status"] == "excluded" for r in roster),
        "pending_eligibility": sum(r["status"] != "excluded" for r in roster),
        "cache_symbol_matches_not_historical_identity_proof": sum(
            r["cache_available"] for r in roster
        ),
        "nonexcluded_cache_matches_not_training_qualified": sum(
            r["cache_available"] and r["status"] != "excluded" for r in roster
        ),
        "unmatched_nonexcluded_ticker_hints": [
            r["candidate_ticker_not_verified"]
            for r in roster
            if not r["cache_available"] and r["status"] != "excluded"
        ],
        "wiki_archive": wiki,
        "nonexcluded_wiki_candidate_matches_not_qualified": sum(
            r["wiki_candidate_history_found_not_qualified"] and r["status"] != "excluded"
            for r in roster
        ),
        "verified_eligible_securities": 0,
        "verified_eligible_fit_dates": 0,
        "expected_postformation_fit_dates": len(fit_sessions),
        "no_reserved_2021_records_admitted": bool((dates.date.dt.year != 2021).all()),
        "local_price_cache_hash": file_hash(cache),
        "cache_lookup_master_hash": file_hash(project / "data/processed/universe_current.parquet"),
        "rights": rights,
        "roster": roster,
        "wmt_split_cache_trace": split_trace,
        "blockers": [
            "No complete qualified price source spans the declared development/evaluation periods",
            "Formation-date identity/domicile/venue and successor histories remain unverified",
            "Yahoo close already reflects splits; applying its split event again double counts it",
            "Complete corporate-action and terminal ledgers are required for the issuer comparison",
        ],
        "first_traces": {
            "active": {
                "security": "CUSIP:191216100",
                "candidate_ticker": "KO",
                "status": "Original COM claim and cache found; training rights and lineage pending",
            },
            "split": {
                "candidate_ticker": "WMT",
                "ratio": 3,
                "first_split_basis_trading_date": "2024-02-26",
                "source": config["evidence_sources"]["wmt_split"],
            },
            "exit": {
                "security": "CUSIP:25490A309",
                "candidate_ticker": "DTV",
                "date": "2015-07-24",
                "cash_per_share": 28.5,
                "successor_ratio": 1.892,
                "source": config["evidence_sources"]["dtv_exit"],
                "status": "Consideration verified; dated prices and successor mark pending",
            },
        },
    }
