from __future__ import annotations

import io
import time
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from typing import Any

import pandas as pd
from exchange_calendars import get_calendar

from worldline_api.http_client import RespectfulHttpClient
from worldline_api.settings import Settings
from worldline_api.sources.base import AdapterResult, ProgressCallback, noop_progress
from worldline_api.storage import merge_parquet, utc_now_iso

NY_TIMEZONE = "America/New_York"
DBNOMICS_SERIES_ENDPOINT = "https://api.db.nomics.world/v22/series/FED/H15/{code}"
FED_H15_TREASURY_CSV = (
    "https://www.federalreserve.gov/datadownload/Output.aspx"
    "?rel=H15&series=bf17364827e38702b42a58cf8eaa3f78&lastobs=&from=&to="
    "&filetype=csv&label=include&layout=seriescolumn&type=package"
)
NY_FED_EFFR_ENDPOINT = "https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json"
TREASURY_REAL_YIELD_ENDPOINT = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
)
OFR_FSI_CSV = "https://www.financialresearch.gov/financial-stress-index/data/fsi.csv"

H15_SERIES: dict[str, dict[str, str]] = {
    "RIFLGFCY02_N.B": {
        "series_id": "treasury_2y",
        "name": "2-year nominal Treasury constant-maturity yield",
        "unit": "percent_per_year",
    },
    "RIFLGFCY10_N.B": {
        "series_id": "treasury_10y",
        "name": "10-year nominal Treasury constant-maturity yield",
        "unit": "percent_per_year",
    },
    "RIFLGFCY10_XII_N.B": {
        "series_id": "treasury_10y_real",
        "name": "10-year inflation-indexed Treasury constant-maturity yield",
        "unit": "percent_per_year",
    },
}

OFR_SERIES: dict[str, dict[str, str]] = {
    "OFR FSI": {
        "series_id": "ofr_fsi",
        "name": "OFR Financial Stress Index",
    },
    "Credit": {
        "series_id": "ofr_fsi_credit",
        "name": "OFR FSI credit contribution",
    },
    "Equity valuation": {
        "series_id": "ofr_fsi_equity_valuation",
        "name": "OFR FSI equity-valuation contribution",
    },
    "Safe assets": {
        "series_id": "ofr_fsi_safe_assets",
        "name": "OFR FSI safe-assets contribution",
    },
    "Funding": {
        "series_id": "ofr_fsi_funding",
        "name": "OFR FSI funding contribution",
    },
    "Volatility": {
        "series_id": "ofr_fsi_volatility",
        "name": "OFR FSI volatility contribution",
    },
    "United States": {
        "series_id": "ofr_fsi_united_states",
        "name": "OFR FSI United States contribution",
    },
    "Other advanced economies": {
        "series_id": "ofr_fsi_other_advanced",
        "name": "OFR FSI other-advanced-economies contribution",
    },
    "Emerging markets": {
        "series_id": "ofr_fsi_emerging_markets",
        "name": "OFR FSI emerging-markets contribution",
    },
}

EXPECTED_SERIES = {
    *(spec["series_id"] for spec in H15_SERIES.values()),
    "fed_funds_effective",
    *(spec["series_id"] for spec in OFR_SERIES.values()),
}


def _ny_release_timestamp(day: Any, *, hour: int, minute: int) -> pd.Timestamp:
    local = pd.Timestamp(day).tz_localize(None).normalize() + timedelta(hours=hour, minutes=minute)
    return local.tz_localize(NY_TIMEZONE).tz_convert("UTC")


def _session_release_timestamps(
    dates: pd.Series | pd.DatetimeIndex,
    *,
    sessions_after: int,
    hour: int,
    minute: int,
) -> list[pd.Timestamp]:
    observations = pd.DatetimeIndex(pd.to_datetime(dates)).tz_localize(None).normalize()
    if observations.empty:
        return []
    calendar = get_calendar("XNYS")
    sessions = calendar.sessions_in_range(
        (observations.min() + timedelta(days=1)).date(),
        (observations.max() + timedelta(days=21)).date(),
    ).tz_localize(None).normalize()
    releases: list[pd.Timestamp] = []
    for observation in observations:
        position = int(sessions.searchsorted(observation, side="right")) + sessions_after - 1
        if position >= len(sessions):
            raise RuntimeError(f"Could not resolve a later NYSE session for {observation.date()}")
        releases.append(_ny_release_timestamp(sessions[position], hour=hour, minute=minute))
    return releases


def _previous_nyse_session(day: date) -> date:
    calendar = get_calendar("XNYS")
    sessions = calendar.sessions_in_range(day - timedelta(days=14), day - timedelta(days=1))
    if sessions.empty:
        raise RuntimeError(f"Could not resolve the NYSE session before {day}")
    return pd.Timestamp(sessions[-1]).date()


def _series_start(
    existing: pd.DataFrame,
    *,
    series_id: str,
    configured_start: date,
    force: bool,
) -> date:
    if force or existing.empty or "series_id" not in existing:
        return configured_start
    rows = existing[existing["series_id"] == series_id]
    if rows.empty:
        return configured_start
    latest = pd.to_datetime(rows["date"], errors="coerce").max()
    if pd.isna(latest):
        return configured_start
    return max(configured_start, latest.date() - timedelta(days=14))


def _common_columns(
    frame: pd.DataFrame,
    *,
    series_id: str,
    name: str,
    unit: str,
    source: str,
    provider: str,
    provider_series: str,
    source_url: str,
    retrieved_at: str,
    availability_rule: str,
    revision_mode: str,
    research_tier: str,
    fallback_used: bool,
) -> pd.DataFrame:
    output = frame.copy()
    output["series_id"] = series_id
    output["name"] = name
    output["unit"] = unit
    output["source"] = source
    output["provider"] = provider
    output["provider_series"] = provider_series
    output["source_url"] = source_url
    output["retrieved_at"] = pd.Timestamp(retrieved_at)
    output["availability_rule"] = availability_rule
    output["revision_mode"] = revision_mode
    output["research_tier"] = research_tier
    output["fallback_used"] = fallback_used
    output["historical_vintage_available"] = False
    return output


def parse_dbnomics_h15(
    payload: dict[str, Any],
    *,
    code: str,
    start: date,
    as_of: date,
    retrieved_at: str,
    fallback_used: bool = False,
) -> pd.DataFrame:
    docs = payload.get("series", {}).get("docs", [])
    if not docs:
        raise RuntimeError(f"DBnomics returned no document for FED/H15/{code}")
    document = docs[0]
    periods = document.get("period", [])
    values = document.get("value", [])
    if len(periods) != len(values):
        raise RuntimeError(f"DBnomics returned misaligned periods and values for {code}")
    spec = H15_SERIES[code]
    frame = pd.DataFrame({"date": periods, "value": values})
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["date", "value"])
    frame = frame[(frame["date"].dt.date >= start) & (frame["date"].dt.date <= as_of)].copy()
    frame["available_at"] = _session_release_timestamps(
        frame["date"], sessions_after=1, hour=16, minute=20
    )
    frame["observation_time"] = frame["date"].dt.tz_localize("UTC")
    return _common_columns(
        frame,
        series_id=spec["series_id"],
        name=spec["name"],
        unit=spec["unit"],
        source="Federal Reserve Board H.15 via DBnomics",
        provider="dbnomics",
        provider_series=f"FED/H15/{code}",
        source_url=f"https://db.nomics.world/FED/H15/{code}",
        retrieved_at=retrieved_at,
        availability_rule=(
            "Observation is published in the next H.15 business-day release at approximately "
            "16:15 America/New_York; 16:20 conservative cutoff"
        ),
        revision_mode="current_revised_history_with_retrieval_snapshots",
        research_tier="core",
        fallback_used=fallback_used,
    )


def parse_federal_reserve_h15_csv(
    body: str,
    *,
    start: date,
    as_of: date,
    retrieved_at: str,
) -> pd.DataFrame:
    raw = pd.read_csv(io.StringIO(body), skiprows=5)
    raw["Time Period"] = pd.to_datetime(raw["Time Period"], errors="coerce")
    mappings = {
        "RIFLGFCY02_N.B": "RIFLGFCY02_N.B",
        "RIFLGFCY10_N.B": "RIFLGFCY10_N.B",
    }
    frames: list[pd.DataFrame] = []
    for code, column in mappings.items():
        if column not in raw:
            continue
        spec = H15_SERIES[code]
        frame = pd.DataFrame(
            {
                "date": raw["Time Period"],
                "value": pd.to_numeric(raw[column], errors="coerce"),
            }
        ).dropna(subset=["date", "value"])
        frame = frame[(frame["date"].dt.date >= start) & (frame["date"].dt.date <= as_of)].copy()
        frame["available_at"] = _session_release_timestamps(
            frame["date"], sessions_after=1, hour=16, minute=20
        )
        frame["observation_time"] = frame["date"].dt.tz_localize("UTC")
        frames.append(
            _common_columns(
                frame,
                series_id=spec["series_id"],
                name=spec["name"],
                unit=spec["unit"],
                source="Federal Reserve Board H.15",
                provider="federal_reserve_ddp",
                provider_series=f"H15/H15/{code}",
                source_url=FED_H15_TREASURY_CSV,
                retrieved_at=retrieved_at,
                availability_rule=(
                    "Observation is published in the next H.15 business-day release at "
                    "approximately 16:15 America/New_York; 16:20 conservative cutoff"
                ),
                revision_mode="current_revised_history_with_retrieval_snapshots",
                research_tier="core",
                fallback_used=True,
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def parse_treasury_real_yield_xml(
    body: str,
    *,
    start: date,
    as_of: date,
    retrieved_at: str,
) -> pd.DataFrame:
    root = ET.fromstring(body)
    namespaces = {
        "atom": "http://www.w3.org/2005/Atom",
        "m": "http://schemas.microsoft.com/ado/2007/08/dataservices/metadata",
        "d": "http://schemas.microsoft.com/ado/2007/08/dataservices",
    }
    rows: list[dict[str, Any]] = []
    for properties in root.findall("atom:entry/atom:content/m:properties", namespaces):
        day = properties.findtext("d:NEW_DATE", namespaces=namespaces)
        value = properties.findtext("d:TC_10YEAR", namespaces=namespaces)
        rows.append({"date": day, "value": value})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["date", "value"])
    frame = frame[(frame["date"].dt.date >= start) & (frame["date"].dt.date <= as_of)].copy()
    frame["available_at"] = [
        _ny_release_timestamp(day, hour=16, minute=30) for day in frame["date"]
    ]
    frame["observation_time"] = frame["date"].dt.tz_localize("UTC")
    spec = H15_SERIES["RIFLGFCY10_XII_N.B"]
    return _common_columns(
        frame,
        series_id=spec["series_id"],
        name="10-year Treasury par real yield",
        unit=spec["unit"],
        source="U.S. Department of the Treasury",
        provider="us_treasury_xml",
        provider_series="daily_treasury_real_yield_curve/TC_10YEAR",
        source_url=TREASURY_REAL_YIELD_ENDPOINT,
        retrieved_at=retrieved_at,
        availability_rule=(
            "Same-day Treasury curve; 16:30 America/New_York conservative fallback cutoff"
        ),
        revision_mode="current_revised_history_with_retrieval_snapshots",
        research_tier="core",
        fallback_used=True,
    )


def parse_ny_fed_effr(
    payload: dict[str, Any],
    *,
    start: date,
    as_of: date,
    retrieved_at: str,
) -> pd.DataFrame:
    frame = pd.DataFrame(payload.get("refRates", []))
    if frame.empty:
        return frame
    frame = frame.rename(columns={"effectiveDate": "date", "percentRate": "value"})
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["date", "value"])
    frame = frame[(frame["date"].dt.date >= start) & (frame["date"].dt.date <= as_of)].copy()
    frame["available_at"] = _session_release_timestamps(
        frame["date"], sessions_after=1, hour=9, minute=15
    )
    frame["observation_time"] = frame["date"].dt.tz_localize("UTC")
    if "revisionIndicator" in frame:
        frame["quality_flag"] = frame["revisionIndicator"].fillna("").astype(str)
    return _common_columns(
        frame[
            [
                column
                for column in ("date", "value", "available_at", "observation_time", "quality_flag")
                if column in frame
            ]
        ],
        series_id="fed_funds_effective",
        name="Effective federal funds rate",
        unit="percent_per_year",
        source="Federal Reserve Bank of New York",
        provider="new_york_fed_markets_api",
        provider_series="EFFR",
        source_url=NY_FED_EFFR_ENDPOINT,
        retrieved_at=retrieved_at,
        availability_rule=(
            "Prior-business-day EFFR published at approximately 09:00 "
            "America/New_York; 09:15 conservative cutoff"
        ),
        revision_mode="official_revision_indicator_with_retrieval_snapshots",
        research_tier="core",
        fallback_used=False,
    )


def parse_ofr_fsi(
    body: str,
    *,
    start: date,
    as_of: date,
    retrieved_at: str,
) -> pd.DataFrame:
    raw = pd.read_csv(io.StringIO(body))
    raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
    raw = raw[(raw["Date"].dt.date >= start) & (raw["Date"].dt.date <= as_of)].copy()
    availability = _session_release_timestamps(raw["Date"], sessions_after=2, hour=16, minute=30)
    frames: list[pd.DataFrame] = []
    for column, spec in OFR_SERIES.items():
        if column not in raw:
            continue
        frame = pd.DataFrame(
            {
                "date": raw["Date"],
                "value": pd.to_numeric(raw[column], errors="coerce"),
                "available_at": availability,
            }
        ).dropna(subset=["date", "value"])
        frame["observation_time"] = frame["date"].dt.tz_localize("UTC")
        frames.append(
            _common_columns(
                frame,
                series_id=spec["series_id"],
                name=spec["name"],
                unit="standardized_index_contribution",
                source="U.S. Office of Financial Research",
                provider="ofr_direct_csv",
                provider_series=column,
                source_url=OFR_FSI_CSV,
                retrieved_at=retrieved_at,
                availability_rule=(
                    "OFR states data are current through two business days prior; "
                    "second later NYSE session at 16:30 America/New_York is used conservatively"
                ),
                revision_mode="revisable_current_history_with_retrieval_snapshots",
                research_tier="auxiliary_requires_ablation",
                fallback_used=False,
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


class MacroContextAdapter:
    """Availability-aware daily rates and stress context without FRED content."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _treasury_real_fallback(
        self,
        client: RespectfulHttpClient,
        *,
        start: date,
        as_of: date,
        retrieved_at: str,
    ) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for year in range(start.year, as_of.year + 1):
            response = client.get(
                TREASURY_REAL_YIELD_ENDPOINT,
                params={
                    "data": "daily_treasury_real_yield_curve",
                    "field_tdr_date_value": str(year),
                },
            )
            frames.append(
                parse_treasury_real_yield_xml(
                    response.text,
                    start=start,
                    as_of=as_of,
                    retrieved_at=retrieved_at,
                )
            )
            if year < as_of.year:
                time.sleep(self.settings.macro_pause_seconds)
        usable = [frame for frame in frames if not frame.empty]
        return pd.concat(usable, ignore_index=True) if usable else pd.DataFrame()

    def ingest(
        self,
        *,
        as_of: date,
        force: bool = False,
        progress: ProgressCallback = noop_progress,
    ) -> AdapterResult:
        output_path = self.settings.processed_dir / "context" / "macro_context.parquet"
        vintage_path = self.settings.processed_dir / "context" / "macro_vintages.parquet"
        existing = pd.read_parquet(output_path) if output_path.exists() else pd.DataFrame()
        retrieved_at = utc_now_iso()
        frames: list[pd.DataFrame] = []
        refreshed: set[str] = set()
        errors: list[str] = []
        fallback_series: set[str] = set()
        total_steps = len(H15_SERIES) + 2
        expected_h15_observation = _previous_nyse_session(as_of)

        with RespectfulHttpClient(
            user_agent="WORLDLINE academic research market-state pipeline/0.2",
            timeout_seconds=self.settings.request_timeout_seconds,
            attempts=self.settings.request_attempts,
        ) as client:
            fallback_h15: set[str] = set()
            fallback_starts: dict[str, date] = {}
            for index, code in enumerate(H15_SERIES, start=1):
                spec = H15_SERIES[code]
                progress(
                    "macro_context",
                    index - 1,
                    total_steps,
                    f"Fetching {spec['series_id']}",
                )
                start = _series_start(
                    existing,
                    series_id=spec["series_id"],
                    configured_start=self.settings.data_start,
                    force=force,
                )
                fallback_starts[code] = start
                try:
                    response = client.get(
                        DBNOMICS_SERIES_ENDPOINT.format(code=code),
                        params={"observations": 1},
                    )
                    frame = parse_dbnomics_h15(
                        response.json(),
                        code=code,
                        start=start,
                        as_of=as_of,
                        retrieved_at=retrieved_at,
                    )
                    if frame.empty:
                        raise RuntimeError("no usable observations in requested period")
                    frames.append(frame)
                    refreshed.add(spec["series_id"])
                    latest_observation = pd.to_datetime(frame["date"]).max().date()
                    if latest_observation < expected_h15_observation:
                        fallback_h15.add(code)
                        fallback_starts[code] = max(
                            self.settings.data_start,
                            latest_observation - timedelta(days=14),
                        )
                        errors.append(
                            f"DBnomics {code}: latest observation {latest_observation} "
                            f"lags expected H.15 observation {expected_h15_observation} for "
                            f"requested session {as_of}; official fallback requested"
                        )
                except Exception as error:  # noqa: BLE001 - source fallback is intentional
                    fallback_h15.add(code)
                    errors.append(f"DBnomics {code}: {type(error).__name__}: {error}")
                time.sleep(self.settings.macro_pause_seconds)

            nominal_fallbacks = fallback_h15 & {"RIFLGFCY02_N.B", "RIFLGFCY10_N.B"}
            if nominal_fallbacks:
                try:
                    board_frame = parse_federal_reserve_h15_csv(
                        client.get(FED_H15_TREASURY_CSV).text,
                        start=min(fallback_starts[code] for code in nominal_fallbacks),
                        as_of=as_of,
                        retrieved_at=retrieved_at,
                    )
                    for code in nominal_fallbacks:
                        series_id = H15_SERIES[code]["series_id"]
                        rows = board_frame[board_frame["series_id"] == series_id].copy()
                        if not rows.empty:
                            frames.append(rows)
                            refreshed.add(series_id)
                            fallback_series.add(series_id)
                except Exception as error:  # noqa: BLE001
                    errors.append(f"Federal Reserve H.15 fallback: {type(error).__name__}: {error}")

            if "RIFLGFCY10_XII_N.B" in fallback_h15:
                series_id = H15_SERIES["RIFLGFCY10_XII_N.B"]["series_id"]
                try:
                    frame = self._treasury_real_fallback(
                        client,
                        start=fallback_starts["RIFLGFCY10_XII_N.B"],
                        as_of=as_of,
                        retrieved_at=retrieved_at,
                    )
                    if not frame.empty:
                        frames.append(frame)
                        refreshed.add(series_id)
                        fallback_series.add(series_id)
                except Exception as error:  # noqa: BLE001
                    errors.append(
                        f"U.S. Treasury real-yield fallback: {type(error).__name__}: {error}"
                    )

            progress(
                "macro_context",
                len(H15_SERIES),
                total_steps,
                "Fetching effective federal funds rate",
            )
            effr_start = _series_start(
                existing,
                series_id="fed_funds_effective",
                configured_start=self.settings.data_start,
                force=force,
            )
            try:
                response = client.get(
                    NY_FED_EFFR_ENDPOINT,
                    params={
                        "startDate": effr_start.isoformat(),
                        "endDate": as_of.isoformat(),
                        "type": "rate",
                    },
                )
                frame = parse_ny_fed_effr(
                    response.json(),
                    start=effr_start,
                    as_of=as_of,
                    retrieved_at=retrieved_at,
                )
                if frame.empty:
                    raise RuntimeError("no usable EFFR observations in requested period")
                frames.append(frame)
                refreshed.add("fed_funds_effective")
            except Exception as error:  # noqa: BLE001
                errors.append(f"New York Fed EFFR: {type(error).__name__}: {error}")

            progress(
                "macro_context",
                len(H15_SERIES) + 1,
                total_steps,
                "Fetching OFR financial stress index",
            )
            ofr_start = min(
                _series_start(
                    existing,
                    series_id=spec["series_id"],
                    configured_start=self.settings.data_start,
                    force=force,
                )
                for spec in OFR_SERIES.values()
            )
            try:
                frame = parse_ofr_fsi(
                    client.get(OFR_FSI_CSV).text,
                    start=ofr_start,
                    as_of=as_of,
                    retrieved_at=retrieved_at,
                )
                if frame.empty:
                    raise RuntimeError("no usable OFR FSI observations in requested period")
                frames.append(frame)
                refreshed.update(frame["series_id"].unique().tolist())
            except Exception as error:  # noqa: BLE001
                errors.append(f"OFR FSI: {type(error).__name__}: {error}")

        usable = [frame for frame in frames if not frame.empty]
        if not usable:
            raise RuntimeError("Macro context ingestion failed: " + " | ".join(errors))
        incoming = pd.concat(usable, ignore_index=True)
        incoming["date"] = pd.to_datetime(incoming["date"])
        incoming["observation_time"] = pd.to_datetime(incoming["observation_time"], utc=True)
        incoming["available_at"] = pd.to_datetime(incoming["available_at"], utc=True)
        incoming["retrieved_at"] = pd.to_datetime(incoming["retrieved_at"], utc=True)

        combined = merge_parquet(
            output_path,
            incoming,
            keys=["date", "series_id"],
            sort_by=["date", "series_id"],
        )
        merge_parquet(
            vintage_path,
            incoming,
            keys=["date", "series_id", "retrieved_at"],
            sort_by=["retrieved_at", "date", "series_id"],
        )
        missing = sorted(EXPECTED_SERIES - refreshed)
        status = "downloaded" if not missing else "partial"
        progress("macro_context", total_steps, total_steps, "Complete")
        return AdapterResult(
            source="macro_context",
            status=status,
            rows=len(combined),
            path=output_path,
            message="" if not missing else f"Refresh missed {len(missing)} series",
            details={
                "refreshed_series": sorted(refreshed),
                "missing_series": missing,
                "fallback_series": sorted(fallback_series),
                "errors": errors,
                "as_of": as_of.isoformat(),
                "vintage_path": str(vintage_path),
                "historical_vintage_note": (
                    "Backfilled history is current/revised, not a historical real-time vintage. "
                    "Retrieval snapshots preserve revisions from this project run onward."
                ),
                "credential_required": False,
            },
        )
