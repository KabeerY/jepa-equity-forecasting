"""Accession/unit-aware extra facts; gate reserved dates before numeric decode."""

from __future__ import annotations

import gzip
import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from information_expansion.facts import payload_cik
from qualify_company_response_v3_filings import section
from worldline_models.response_v2.windows import SessionClock

from .common import BASE, PROJECT, SOURCE, read, save, sha

EXTRA = (
    "log_assets_USD",
    "liabilities_assets",
    "current_ratio",
    "comparable_share_count_change_1y",
)
CONCEPTS = {
    "us-gaap": {
        "Liabilities": "USD",
        "AssetsCurrent": "USD",
        "LiabilitiesCurrent": "USD",
        "CommonStockSharesOutstanding": "shares",
    },
    "dei": {"EntityCommonStockSharesOutstanding": "shares"},
}


def extract(blob, cik):
    rows = []
    for taxonomy, concepts in CONCEPTS.items():
        start = re.search(rb'"' + taxonomy.encode() + rb'"\s*:\s*\{', blob)
        if start is None:
            continue
        namespace = section(blob, start.end() - 1)
        for concept, unit in concepts.items():
            match = re.search(rb'"' + concept.encode() + rb'"\s*:\s*\{', namespace)
            if match is None:
                continue
            obj = section(namespace, match.end() - 1)
            match = re.search(rb'"' + unit.encode() + rb'"\s*:\s*\[', obj)
            if match is None:
                continue
            observations = section(obj, match.end() - 1)
            for match in re.finditer(rb"\{[^{}]*\}", observations):
                raw = match.group(0)
                dates = {}
                for field in ("filed", "start", "end"):
                    m = re.search(rb'"' + field.encode() + rb'"\s*:\s*"([0-9-]+)"', raw)
                    dates[field] = m.group(1).decode() if m else None
                filed, end = dates["filed"], dates["end"]
                if (
                    filed is None
                    or end is None
                    or not ("2010-01-01" <= filed <= "2026-08-27" and end <= filed)
                ):
                    continue
                if any(
                    value is not None and value.startswith("2021")
                    for value in dates.values()
                ):
                    continue
                if re.search(rb'"fy"\s*:\s*2021(?:[,}])', raw):
                    continue
                if (
                    dates["start"]
                    and dates["start"] < "2021-01-01" < filed
                    and filed >= "2022-01-01"
                ):
                    continue
                # Only now deserialize a numeric value.
                observation = json.loads(raw)
                if observation.get("form") not in ("10-Q", "10-K", "10-Q/A", "10-K/A"):
                    continue
                rows.append(
                    {
                        "cik": cik,
                        "concept": concept,
                        "taxonomy": taxonomy,
                        "unit": unit,
                        "value": float(observation["val"]),
                        "filed_at": filed,
                        "period_start": dates["start"],
                        "period_end": end,
                        "accession": observation["accn"],
                        "form": observation["form"],
                    }
                )
    return rows


def materialize():
    assert not (SOURCE / "extra_fact_events.json").exists()
    roots = [
        PROJECT / "data/raw/fundamentals/sec_companyfacts/2026-08-29",
        PROJECT
        / "data/raw/fundamentals/company_response_v3_original_cohort_sec/2026-11-13",
    ]
    paths = {p.name: p for p in roots[0].glob("*.json.gz")}
    paths.update({p.name: p for p in roots[1].glob("*.json.gz")})
    rows, sources = [], []
    for i, path in enumerate(sorted(paths.values())):
        cik = re.search(r"CIK([0-9]+)", path.name).group(1).zfill(10)
        blob = gzip.decompress(path.read_bytes())
        assert payload_cik(blob) == cik, path.name
        records = extract(blob, cik)
        rows.extend(records)
        sources.append(
            {"cik": cik, "path": path, "sha256": sha(path), "records": len(records)}
        )
        if i % 100 == 0:
            print({"extra_facts_sources": i, "total": len(paths)}, flush=True)
    frame = pd.DataFrame(rows)
    for key in ("filed_at", "period_start", "period_end"):
        frame[key] = pd.to_datetime(frame[key], errors="coerce")
        assert not frame[key].dropna().dt.year.eq(2021).any()
    SOURCE.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(SOURCE / "extra_facts.parquet", index=False)
    assets = pd.read_parquet(
        BASE / "qualified_facts.parquet", filters=[("concept", "==", "Assets")]
    )
    frame = pd.concat([frame, assets], ignore_index=True)
    frame = frame.sort_values(["filed_at", "cik", "accession", "period_end"])
    clock, events, history = SessionClock(), [], defaultdict(list)
    meta = read(BASE / "broad/manifest.json")
    split_dates = read(SOURCE / "split_dates.json")
    cik_tickers = defaultdict(list)
    for cik, ticker in zip(meta["ciks"], meta["tickers"], strict=True):
        cik_tickers[cik].append(ticker)
    for (cik, accession), group in frame.groupby(["cik", "accession"], sort=False):
        filed = str(pd.Timestamp(group.filed_at.max()).date())
        available = clock.shift(
            clock.calendar.date_to_session(
                pd.Timestamp(filed), direction="next"
            ).strftime("%Y-%m-%d"),
            1,
        )
        values, periods, evidence = {}, {}, {}
        a = group.loc[group.concept.eq("Assets")]
        if len(a):
            end = a.period_end.max()
            selected = a.loc[a.period_end.eq(end), "value"].unique()
            if (
                len(selected) == 1
                and selected[0] > 0
                and (pd.Timestamp(filed) - end).days <= 460
            ):
                value = float(selected[0])
                values[EXTRA[0]], periods[EXTRA[0]] = (
                    float(np.log(value)),
                    str(end.date()),
                )
                evidence[EXTRA[0]] = {
                    "concept": "Assets",
                    "unit": "log(USD)",
                    "accession": accession,
                }
                b = group.loc[
                    group.concept.eq("Liabilities") & group.period_end.eq(end), "value"
                ].unique()
                if len(b) == 1 and b[0] >= 0:
                    values[EXTRA[1]], periods[EXTRA[1]] = (
                        float(b[0] / value),
                        str(end.date()),
                    )
                    evidence[EXTRA[1]] = {
                        "concept": "Liabilities/Assets",
                        "unit": "USD/USD",
                        "accession": accession,
                    }
                ac = group.loc[
                    group.concept.eq("AssetsCurrent") & group.period_end.eq(end),
                    "value",
                ].unique()
                lc = group.loc[
                    group.concept.eq("LiabilitiesCurrent") & group.period_end.eq(end),
                    "value",
                ].unique()
                if len(ac) == len(lc) == 1 and ac[0] >= 0 and lc[0] > 0:
                    values[EXTRA[2]], periods[EXTRA[2]] = (
                        float(ac[0] / lc[0]),
                        str(end.date()),
                    )
                    evidence[EXTRA[2]] = {
                        "concept": "AssetsCurrent/LiabilitiesCurrent",
                        "unit": "USD/USD",
                        "accession": accession,
                    }
        shares = group.loc[group.unit.eq("shares")].sort_values("period_end")
        candidates = []
        for concept, records in shares.groupby("concept"):
            end = records.period_end.max()
            unique = records.loc[records.period_end.eq(end), "value"].unique()
            if (
                len(unique) != 1
                or unique[0] <= 0
                or (pd.Timestamp(filed) - end).days > 180
            ):
                continue
            key = (cik, concept)
            known = history[key]
            earlier = [
                p
                for p in known
                if p["period"] < end
                and p["filed"] <= filed
                and 330 <= (end - p["period"]).days <= 410
            ]
            if earlier:
                prior = max(
                    earlier, key=lambda p: (p["period"], p["filed"], p["accession"])
                )
                start = str(prior["period"].date())
                split = any(
                    start < d <= filed
                    for ticker in cik_tickers[cik]
                    for d in split_dates.get(ticker, [])
                )
                crosses_reserve = start < "2021-01-01" and filed >= "2022-01-01"
                if not split and not crosses_reserve:
                    candidates.append(
                        {
                            "value": float(unique[0] / prior["value"] - 1),
                            "period": str(end.date()),
                            "concept": concept,
                            "prior_accession": prior["accession"],
                            "duration_days": int((end - prior["period"]).days),
                        }
                    )
            known.append(
                {
                    "value": float(unique[0]),
                    "period": end,
                    "filed": filed,
                    "accession": accession,
                }
            )
        # Prefer a non-dimensional us-gaap whole-entity concept; do not mix a
        # DEI cover count with GAAP counts or silently aggregate share classes.
        if candidates:
            candidates.sort(
                key=lambda c: (
                    c["concept"] != "CommonStockSharesOutstanding",
                    c["period"],
                )
            )
            c = candidates[0]
            values[EXTRA[3]], periods[EXTRA[3]] = c["value"], c["period"]
            evidence[EXTRA[3]] = {
                **c,
                "unit": "shares/shares - 1",
                "accession": accession,
                "split_overlap": False,
            }
        values = {k: v for k, v in values.items() if np.isfinite(v)}
        if values:
            annual = group.form.astype(str).str.startswith("10-K").any()
            events.append(
                {
                    "cik": cik,
                    "accession": accession,
                    "filed_at": filed,
                    "available_session": available,
                    "values": values,
                    "periods": periods,
                    "evidence": evidence,
                    "stale_days": 460 if annual else 150,
                }
            )
    save(
        SOURCE / "extra_fact_events.json",
        {
            "fields": EXTRA,
            "events": events,
            "sources": sources,
            "reserved_2021_numeric_read": False,
            "original_acceptance_timestamps_verified": False,
            "publication_clock": "filed date + one exchange session, available by that session's 18NY cutoff",
            "vintage": "modern CompanyFacts; not complete original-vintage filings",
        },
    )
    print(
        {"extra_facts_complete": True, "records": len(rows), "events": len(events)},
        flush=True,
    )


if __name__ == "__main__":
    materialize()
