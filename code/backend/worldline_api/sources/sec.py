from __future__ import annotations

import time
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd

from worldline_api.http_client import RespectfulHttpClient
from worldline_api.settings import Settings
from worldline_api.sources.base import AdapterResult, ProgressCallback, noop_progress
from worldline_api.storage import merge_parquet, read_gzip_json, write_gzip_json_atomic

COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SELECTED_FACTS = {
    "Assets",
    "AssetsCurrent",
    "CashAndCashEquivalentsAtCarryingValue",
    "CommonStocksIncludingAdditionalPaidInCapital",
    "EarningsPerShareDiluted",
    "Liabilities",
    "LiabilitiesCurrent",
    "LongTermDebtCurrent",
    "LongTermDebtNoncurrent",
    "NetCashProvidedByUsedInOperatingActivities",
    "NetIncomeLoss",
    "OperatingIncomeLoss",
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "StockholdersEquity",
    "WeightedAverageNumberOfDilutedSharesOutstanding",
}
ALLOWED_FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A"}


def _valid_user_agent(value: str | None) -> bool:
    if not value:
        return False
    lowered = value.lower()
    return "@" in value and "contact@example.com" not in lowered


def _fact_rows(
    payload: dict[str, Any], *, ticker: str, cik: str, retrieved_at: str, as_of: date
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    facts = payload.get("facts", {}).get("us-gaap", {})
    for concept in sorted(SELECTED_FACTS):
        fact = facts.get(concept)
        if not fact:
            continue
        for unit, observations in fact.get("units", {}).items():
            for observation in observations:
                filed = pd.to_datetime(observation.get("filed"), errors="coerce")
                if (
                    observation.get("form") not in ALLOWED_FORMS
                    or pd.isna(filed)
                    or filed.date() > as_of
                ):
                    continue
                rows.append(
                    {
                        "ticker": ticker,
                        "cik": cik,
                        "taxonomy": "us-gaap",
                        "concept": concept,
                        "label": fact.get("label"),
                        "description": fact.get("description"),
                        "unit": unit,
                        "value": observation.get("val"),
                        "period_start": observation.get("start"),
                        "period_end": observation.get("end"),
                        "filed_at": observation.get("filed"),
                        "accession": observation.get("accn"),
                        "fiscal_year": observation.get("fy"),
                        "fiscal_period": observation.get("fp"),
                        "form": observation.get("form"),
                        "frame": observation.get("frame"),
                        "retrieved_at": retrieved_at,
                    }
                )
    return rows


class SecCompanyFactsAdapter:
    """Resumable, rate-capped SEC CompanyFacts ingestion.

    This deliberately avoids the current ~1.4 GB bulk archive. Raw per-company
    responses are gzip-cached by retrieval date so an interrupted 503-company
    run can resume without repeating completed requests.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def ingest(
        self,
        *,
        universe: pd.DataFrame,
        as_of: date,
        force: bool = False,
        progress: ProgressCallback = noop_progress,
    ) -> AdapterResult:
        if not _valid_user_agent(self.settings.sec_user_agent):
            return AdapterResult(
                source="sec_companyfacts",
                status="blocked_missing_contact",
                message="SEC_USER_AGENT must contain a real contact email",
                details={"required_for_fundamentals": True},
            )

        retrieved_at = datetime.now(UTC)
        retrieved_iso = retrieved_at.isoformat()
        raw_root = self.settings.raw_dir / "fundamentals" / "sec_companyfacts"
        output_path = self.settings.processed_dir / "fundamentals" / "companyfacts.parquet"
        securities = universe[["ticker", "cik"]].drop_duplicates().sort_values("ticker")
        # CompanyFacts is issuer-level. Some S&P 500 securities are separate
        # share classes of the same issuer (for example GOOG/GOOGL), so fetch
        # and store each CIK once. Downstream stock features join through the
        # universe's ticker -> CIK mapping instead of duplicating filings.
        entities = securities.drop_duplicates(subset=["cik"]).to_dict("records")
        rows: list[dict[str, Any]] = []
        failures: list[dict[str, str]] = []
        pause = 1.0 / self.settings.sec_requests_per_second

        with RespectfulHttpClient(
            user_agent=self.settings.sec_user_agent,
            timeout_seconds=self.settings.request_timeout_seconds,
            attempts=self.settings.request_attempts,
        ) as client:
            for index, entity in enumerate(entities, start=1):
                ticker = str(entity["ticker"])
                cik = str(entity["cik"]).zfill(10)
                progress(
                    "sec_companyfacts",
                    index - 1,
                    len(entities),
                    f"CompanyFacts {ticker} ({index}/{len(entities)})",
                )
                raw_path = raw_root / retrieved_at.date().isoformat() / f"CIK{cik}.json.gz"
                try:
                    if raw_path.exists() and not force:
                        payload = read_gzip_json(raw_path)
                    else:
                        response = client.get(COMPANYFACTS_URL.format(cik=cik))
                        payload = response.json()
                        write_gzip_json_atomic(raw_path, payload)
                        if index < len(entities):
                            time.sleep(pause)
                    rows.extend(
                        _fact_rows(
                            payload,
                            ticker=ticker,
                            cik=cik,
                            retrieved_at=retrieved_iso,
                            as_of=as_of,
                        )
                    )
                except Exception as error:  # keep the long run resumable
                    failures.append({"ticker": ticker, "cik": cik, "error": str(error)})

        if not rows:
            raise RuntimeError("SEC CompanyFacts produced no selected fundamentals")
        incoming = pd.DataFrame(rows)
        for column in ("period_start", "period_end", "filed_at"):
            incoming[column] = pd.to_datetime(incoming[column], errors="coerce")
        combined = merge_parquet(
            output_path,
            incoming,
            keys=["cik", "concept", "unit", "accession", "period_end"],
            sort_by=["filed_at", "ticker", "concept", "period_end"],
        )
        progress("sec_companyfacts", len(entities), len(entities), "Complete")
        return AdapterResult(
            source="sec_companyfacts",
            status="downloaded" if not failures else "partial",
            rows=len(combined),
            path=output_path,
            message=f"{len(failures)} company requests failed" if failures else "",
            details={
                "securities_requested": len(securities),
                "issuers_requested": len(entities),
                "issuers_failed": len(failures),
                "shared_cik_security_count": len(securities) - len(entities),
                "join_key": "cik",
                "failures": failures[:25],
                "requests_per_second_cap": self.settings.sec_requests_per_second,
                "bulk_archive_avoided": True,
                "availability_column": "filed_at",
                "as_of": as_of.isoformat(),
            },
        )
