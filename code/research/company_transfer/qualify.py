"""Measure reporting support; no held-out target statistics or model selection."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, timedelta

import numpy as np

from .common import BASE, PROJECT, RUN, read, save, sha, utc
from .source import RepairedView

FIELDS = ("operating_cash_flow_quarter_assets", "capex_quarter_assets")
FOLDS = {
    "pretrain": ("2010-01-01", "2014-12-31"),
    "fit": ("2015-01-01", "2018-12-31"),
    "select": ("2019-01-01", "2019-12-31"),
    "calibrate": ("2020-01-01", "2020-12-31"),
    "development": ("2023-01-01", "2026-08-27"),
}


def daydiff(a, b):
    return (date.fromisoformat(a) - date.fromisoformat(b)).days


def reporting_events():
    source = read(BASE / "fact_events.json")
    rows, rejected = [], Counter()
    for e in source["cashflow"]:
        if not all(k in e["values"] for k in FIELDS):
            rejected["missing_same_accession_pair"] += 1
            continue
        evidence = [e["evidence"][k] for k in FIELDS]
        if not all(v.get("period_end") == e["period_end"] and v.get("accession") == e["accession"] and 71 <= v.get("days", 0) <= 111 for v in evidence):
            rejected["incompatible_quarter_or_accession"] += 1
            continue
        if evidence[0]["days"] != evidence[1]["days"]:
            rejected["different_flow_durations"] += 1
            continue
        dates = [e["filed_at"], e["available_session"], e["period_end"]]
        dates += [v["prior_period_end"] for v in evidence if v.get("prior_period_end")]
        if any(x.startswith("2021") for x in dates) or not 0 <= daydiff(e["filed_at"], e["period_end"]) <= 180:
            rejected["reserved_or_stale"] += 1
            continue
        values = np.asarray([e["values"][k] for k in FIELDS], float)
        if not np.isfinite(values).all() or values[1] < 0:
            rejected["invalid_amount"] += 1
            continue
        rows.append({k: e[k] for k in ("cik", "accession", "filed_at", "available_session", "period_end")} | {"values": values.tolist(), "evidence": evidence})
    grouped = defaultdict(list)
    for e in rows:
        grouped[(e["cik"], e["period_end"])].append(e)
    result = defaultdict(list)
    for (cik, _), events in grouped.items():
        earliest = min(e["available_session"] for e in events)
        tied = [e for e in events if e["available_session"] == earliest]
        if len({tuple(e["values"]) for e in tied}) != 1:
            rejected["conflicting_first_publication"] += 1
            continue
        e = min(tied, key=lambda v: v["accession"])
        result[cik].append(e)
    return {k: sorted(v, key=lambda e: e["period_end"]) for k, v in result.items()}, rejected


def prepare():
    assert not (RUN / "qualification.json").exists(), "Qualification is immutable"
    view = RepairedView()
    by_cik, rejected = reporting_events()
    prior_file = PROJECT / "artifacts/research/response_function_qualification_2026-11-15_v2/data/normalization.json"
    prior = set(read(prior_file)["prior_ciks"])
    roles = np.asarray(view.split).copy()
    roles[np.isin(view.ciks, list(prior))] = "prior_reference_excluded"
    all_rows = []
    for asset in np.flatnonzero(view.canonical):
        cik = str(view.ciks[asset])
        if cik in prior:
            continue
        events = by_cik.get(cik, [])
        for j, old in enumerate(events[:-1]):
            new = events[j + 1]
            if not 71 <= daydiff(new["period_end"], old["period_end"]) <= 111:
                rejected["missing_adjacent_fiscal_quarter"] += 1
                continue
            issue = int(np.searchsorted(view.sessions, old["available_session"], side="right"))
            maturity = int(np.searchsorted(view.sessions, new["available_session"], side="right"))
            if issue < 126 or maturity >= len(view.sessions) or view.segment[issue - 126] != view.segment[maturity]:
                rejected["history_maturity_or_reserved_gap"] += 1
                continue
            cutoff = str(view.sessions[issue - 1])
            if not (old["available_session"] <= cutoff < new["period_end"] < new["available_session"] < str(view.sessions[maturity])) or maturity - issue < 20:
                rejected["not_a_future_business_period"] += 1
                continue
            fold = next((k for k, (start, end) in FOLDS.items() if start <= view.sessions[issue] <= view.sessions[maturity] <= end), None)
            if fold is None:
                rejected["outside_whole_fold"] += 1
                continue
            historical = np.asarray(view.arrays["stock"][issue - 126 : issue, asset, 0])
            if np.isfinite(historical).sum() < 101 or not np.isfinite(view.arrays["close"][issue - 1, asset]):
                rejected["insufficient_price_history"] += 1
                continue
            known = [e for e in events[: j + 1] if e["available_session"] <= cutoff]
            # Next-quarter calendar is estimated from the old report only. The
            # realized future period end must not choose an input/baseline.
            expected_next_end = (date.fromisoformat(old["period_end"]) + timedelta(days=91)).isoformat()
            seasonal = [e for e in known if 350 <= daydiff(expected_next_end, e["period_end"]) <= 380]
            seasonal_event = seasonal[-1] if seasonal else old
            recent = sorted(known, key=lambda e: e["period_end"], reverse=True)[:4]
            context = np.zeros(19, float)
            for q, event in enumerate(recent):
                context[q * 2 : q * 2 + 2] = event["values"]
                context[8 + q] = 1
                context[12 + q] = daydiff(cutoff, event["period_end"]) / 460
            context[16:18] = seasonal_event["values"]
            context[18] = bool(seasonal)
            all_rows.append({
                "issue": issue, "maturity": maturity, "asset": int(asset), "cik": cik,
                "role": str(roles[asset]), "fold": fold, "issue_date": str(view.sessions[issue]),
                "cutoff": cutoff, "target_period": new["period_end"], "target_available": new["available_session"],
                "old_accession": old["accession"], "target_accession": new["accession"],
                "past_accessions": [e["accession"] for e in recent], "past_available": [e["available_session"] for e in recent],
                "target": new["values"], "business_context": context.tolist(),
                "baseline": seasonal_event["values"], "previous": old["values"],
            })
    # Outcome values are retained privately for the separately frozen experiment,
    # but never summarized, plotted or scored by this support census.
    save(RUN / "data/business_events.json", all_rows)
    summary = {}
    for fold in FOLDS:
        selected = [e for e in all_rows if e["fold"] == fold]
        by_role = {}
        for role in sorted({e["role"] for e in selected}):
            group = [e for e in selected if e["role"] == role]
            by_role[role] = {
                "rows": len(group), "issuers": len({e["cik"] for e in group}),
                "issue_dates": len({e["issue_date"] for e in group}),
                "calendar_quarters": len({(e["issue_date"][:4], (int(e["issue_date"][5:7]) - 1) // 3) for e in group}),
                "seasonal_baseline_available": sum(bool(e["business_context"][18]) for e in group),
            }
        summary[fold] = by_role
    minimums = {"pretrain": (1500, 100), "fit": (1500, 100), "select": (250, 100), "development": (750, 100)}
    support_pass = all(summary[f].get("fit", {}).get("rows", 0) >= n and summary[f].get("fit", {}).get("issuers", 0) >= c for f, (n, c) in minimums.items())
    save(RUN / "qualification.json", {
        "created_at": utc(), "task": "next reported quarter operating cash flow and capex; primary their difference / reporting-date assets",
        "folds": FOLDS, "support": summary, "minimum_support": minimums, "support_pass": support_pass,
        "rejected_counts": rejected, "values_summarized_or_model_scores_inspected": False,
        "event_file_sha256": sha(RUN / "data/business_events.json"),
        "sources": {str(p.relative_to(PROJECT)): sha(p) for p in (BASE / "fact_events.json", BASE / "fact_sources.json", prior_file)},
        "label_clock": "qualified filed date + one exchange session; issue on following session, full target maturity inside fold",
        "quarter_semantics": "same accession/assets denominator and equal 71-111 day periods; direct quarter or compatible as-known YTD difference",
        "numeric_2021_read": False, "classification_labels": 0, "identity_labels": 0,
        "measurement_limits": ["modern CompanyFacts do not certify original-vintage completeness", "file-date clock is approximate", "current-constituent conditioned", "FCF/assets is an accounting outcome, not investor return or identity truth"],
    })
    print({"business_support": summary, "support_pass": support_pass}, flush=True)


if __name__ == "__main__":
    prepare()
