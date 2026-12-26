"""Date-filtered SEC records and accession-consistent cash-flow extensions."""

from __future__ import annotations

import gzip
import json
import re

import numpy as np
import pandas as pd

from qualify_company_response_v3_filings import section
from worldline_models.company_response_v3_1.facts import FIELDS, TAGS, accession_events

from .common import PROJECT, RUN, save, sha

FLOW_TAGS = {
    "NetCashProvidedByUsedInOperatingActivities": "operating_cash_flow",
    "PaymentsToAcquirePropertyPlantAndEquipment": "capex",
}
EXTRA_FIELDS = (
    "operating_cash_flow_annual_assets",
    "operating_cash_flow_quarter_assets",
    "capex_annual_assets",
    "capex_quarter_assets",
)
ALL_FIELDS = tuple(FIELDS) + EXTRA_FIELDS


def payload_cik(blob):
    match = re.search(rb'"cik"\s*:\s*"?([0-9]+)"?', blob[:1000])
    return match.group(1).decode().zfill(10) if match else None


def extract(blob, cik, *, end="2026-08-27"):
    """SEC standard us-gaap objects only; date strings gate every numeric decode."""
    namespace = re.search(rb'"us-gaap"\s*:\s*\{', blob)
    if namespace is None:
        return []
    rows = []
    tail = blob[namespace.end() - 1 :]
    # CompanyFacts exposes standardized taxonomies; refuse another taxonomy's tail.
    next_tax = re.search(rb'"(?:ifrs-full|dei)"\s*:\s*\{', tail[1:])
    if next_tax is not None:
        tail = tail[: next_tax.start() + 1]
    for tag in (*TAGS, *FLOW_TAGS):
        match = re.search(rb'"' + tag.encode() + rb'"\s*:\s*\{', tail)
        if match is None:
            continue
        concept = section(tail, match.end() - 1)
        usd = re.search(rb'"USD"\s*:\s*\[', concept)
        if usd is None:
            continue
        observations = section(concept, usd.end() - 1)
        for item in re.finditer(rb"\{[^{}]*\}", observations):
            raw = item.group(0)
            dates = {
                key: (
                    m.group(1).decode()
                    if (
                        m := re.search(
                            rb'"' + key.encode() + rb'"\s*:\s*"([0-9-]+)"', raw
                        )
                    )
                    else None
                )
                for key in ("filed", "start", "end")
            }
            filed, finish, start = dates["filed"], dates["end"], dates["start"]
            if (
                filed is None
                or finish is None
                or not ("2010-01-01" <= filed <= end and finish <= filed)
            ):
                continue
            if any(d is not None and d[:4] == "2021" for d in dates.values()):
                continue
            if (
                min(d for d in (start, finish) if d is not None)[:4]
                < "2021"
                < filed[:4]
            ):
                continue
            if start is not None and start[:4] < "2021" < finish[:4]:
                continue
            if re.search(rb'"fy"\s*:\s*2021(?:[,}])', raw):
                continue
            value = json.loads(raw)
            if value.get("form") not in ("10-K", "10-Q", "10-K/A", "10-Q/A"):
                continue
            rows.append(
                {
                    "cik": cik,
                    "concept": tag,
                    "unit": "USD",
                    "value": float(value["val"]),
                    "accession": value["accn"],
                    "filed_at": filed,
                    "period_start": start,
                    "period_end": finish,
                    "fiscal_year": value.get("fy"),
                    "fiscal_period": value.get("fp"),
                    "form": value["form"],
                }
            )
    return rows


def cashflow_events(frame, clock):
    if frame.empty:
        return []
    f = frame.copy()
    for c in ("filed_at", "period_start", "period_end"):
        f[c] = pd.to_datetime(f[c], errors="coerce")
    f = f.sort_values(["filed_at", "accession", "period_end"])
    history = {}
    events = []
    for (cik, acc), group in f.groupby(["cik", "accession"], sort=False):
        filed = group.filed_at.max()
        end = group.period_end.max()
        if (filed - end).days > 460:
            continue
        assets = group.loc[group.concept.eq("Assets") & group.period_end.eq(end)]
        if assets.empty or assets.value.nunique() != 1 or assets.value.iloc[0] <= 0:
            continue
        denominator = float(assets.value.iloc[0])
        values = {}
        evidence = {}
        for concept, prefix in FLOW_TAGS.items():
            flows = group.loc[
                group.concept.eq(concept) & group.period_start.notna()
            ].copy()
            flows["duration"] = (flows.period_end - flows.period_start).dt.days + 1
            known = history.setdefault((cik, concept), [])
            for _, row in flows.sort_values("period_end").iterrows():
                if not np.isfinite(row.value):
                    continue
                duplicate = flows.loc[
                    flows.period_end.eq(row.period_end)
                    & flows.period_start.eq(row.period_start)
                ]
                if duplicate.value.nunique() != 1:
                    continue
                current = {
                    "start": row.period_start,
                    "end": row.period_end,
                    "filed": filed,
                    "value": float(row.value),
                    "accession": acc,
                }
                if row.period_end == end and not (prefix == "capex" and row.value < 0):
                    derived = None
                    if abs(row.duration - 365) <= 45:
                        name = prefix + "_annual_assets"
                        values[name] = float(row.value / denominator)
                        evidence[name] = {
                            "accession": acc,
                            "period_start": str(row.period_start.date()),
                            "period_end": str(end.date()),
                            "days": int(row.duration),
                            "unit": "USD/USD",
                            "derivation": "annual_as_reported",
                        }
                    if abs(row.duration - 91) <= 20:
                        derived = (float(row.value), None, int(row.duration))
                    elif 150 <= row.duration <= 410:
                        prior = [
                            p
                            for p in known
                            if p["start"] == row.period_start
                            and p["filed"] <= filed
                            and 71 <= (end - p["end"]).days <= 111
                        ]
                        if prior:
                            p = max(
                                prior,
                                key=lambda v: (v["end"], v["filed"], v["accession"]),
                            )
                            derived = (
                                float(row.value - p["value"]),
                                p,
                                int((end - p["end"]).days),
                            )
                    if derived is not None and not (
                        prefix == "capex" and derived[0] < 0
                    ):
                        amount, p, days = derived
                        name = prefix + "_quarter_assets"
                        values[name] = amount / denominator
                        evidence[name] = {
                            "accession": acc,
                            "prior_accession": p["accession"] if p else None,
                            "prior_period_end": str(p["end"].date()) if p else None,
                            "period_end": str(end.date()),
                            "days": days,
                            "concept": concept,
                            "unit": "USD/USD",
                            "derivation": "compatible_ytd_difference"
                            if p
                            else "quarter_as_reported",
                        }
                known.append(current)
        if values:
            day = clock.calendar.date_to_session(
                filed.normalize(), direction="next"
            ).strftime("%Y-%m-%d")
            released = clock.shift(day, 1)
            events.append(
                {
                    "cik": cik,
                    "accession": acc,
                    "filed_at": str(filed.date()),
                    "available_session": released,
                    "period_end": str(end.date()),
                    "values": values,
                    "evidence": evidence,
                }
            )
    return events


def materialize():
    from worldline_models.response_v2.windows import SessionClock

    clock = SessionClock()
    rows = []
    sources = []
    roots = [
        PROJECT / "data/raw/fundamentals/sec_companyfacts/2026-08-29",
        PROJECT
        / "data/raw/fundamentals/company_response_v3_original_cohort_sec/2026-11-13",
    ]
    # Original issuer records take the explicitly repaired acquisition route.
    selected = {p.name: p for p in roots[0].glob("*.json.gz")}
    selected.update({p.name: p for p in roots[1].glob("*.json.gz")})
    for i, path in enumerate(sorted(selected.values())):
        cik = re.search(r"CIK([0-9]+)", path.name).group(1).zfill(10)
        blob = gzip.decompress(path.read_bytes())
        assert payload_cik(blob) == cik, path.name
        parsed = extract(blob, cik)
        rows.extend(parsed)
        sources.append(
            {
                "cik": cik,
                "path": str(path.relative_to(PROJECT)),
                "sha256": sha(path),
                "records": len(parsed),
            }
        )
        if i % 100 == 0:
            print({"SEC_sources_done": i, "total": len(selected)}, flush=True)
    frame = pd.DataFrame(rows)
    for c in ("filed_at", "period_start", "period_end"):
        frame[c] = pd.to_datetime(frame[c], errors="coerce")
    RUN.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(RUN / "qualified_facts.parquet", index=False)
    core = accession_events(frame, clock)
    for event in core:
        event["available_session"] = (
            pd.Timestamp(event["available_at"], unit="ns", tz="UTC")
            .tz_convert("America/New_York")
            .strftime("%Y-%m-%d")
        )
    extended = cashflow_events(frame, clock)
    save("fact_events.json", {"fields": ALL_FIELDS, "core": core, "cashflow": extended})
    save(
        "fact_sources.json",
        {
            "sources": sources,
            "records": len(frame),
            "core_events": len(core),
            "cashflow_events": len(extended),
            "periods_and_publications_2021_excluded_before_numeric_decode": True,
            "accepted_timestamp_records": 0,
            "publication_clock": "filed_date_plus_one_exchange_session_18NY_assumption",
            "vintage": "modern CompanyFacts; original acceptance/revision completeness unproven",
        },
    )
    print(
        {
            "facts_complete": True,
            "records": len(frame),
            "sources": len(selected),
            "cashflow_events": len(extended),
        },
        flush=True,
    )


if __name__ == "__main__":
    materialize()
