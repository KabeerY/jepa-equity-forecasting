"""Conservative accession-level company state; no current ticker joins or future restatements."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = ("cash_assets", "complete_debt_assets", "operating_margin", "revenue_change")
TAGS = {
    "Assets": "USD",
    "CashAndCashEquivalentsAtCarryingValue": "USD",
    "LongTermDebtCurrent": "USD",
    "LongTermDebtNoncurrent": "USD",
    "OperatingIncomeLoss": "USD",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "USD",
    "Revenues": "USD",
    "SalesRevenueNet": "USD",
}


def signed_change(current, prior):
    return (current - prior) / abs(prior) if abs(prior) > 1e-8 else np.nan


def accession_events(frame: pd.DataFrame, clock) -> list[dict]:
    """Both sides of every ratio share accession and period; prior growth is already public."""
    if frame.empty:
        return []
    frame = frame.copy()
    frame["cik"] = frame.cik.astype(str).str.replace(r"\D", "", regex=True).str.zfill(10)
    frame = frame.loc[frame.concept.isin(TAGS)]
    frame = frame.loc[frame.unit.eq(frame.concept.map(TAGS)) & np.isfinite(frame.value)]
    for col in ("filed_at", "period_start", "period_end"):
        frame[col] = pd.to_datetime(frame[col], errors="coerce").dt.tz_localize(None)
    frame = frame.loc[
        frame.filed_at.notna()
        & frame.period_end.notna()
        & (frame.period_end <= frame.filed_at)
        & frame.form.astype(str).str.startswith(("10-K", "10-Q"))
    ]
    events, past_revenue = [], {}
    for (cik, accession), group in frame.groupby(["cik", "accession"], sort=False):
        filed = group.filed_at.max()
        # Same-day acceptance is unavailable in this cache. An extra exchange session is explicit.
        session = clock.calendar.date_to_session(filed.normalize(), direction="next").strftime(
            "%Y-%m-%d"
        )
        release = clock.shift(session, 1)
        cutoff = int(pd.Timestamp(clock.issue(release)).value)
        period = group.period_end.max()
        rows = group.loc[group.period_end.eq(period)].copy()
        form = str(rows.form.iloc[0])
        annual = form.startswith("10-K")
        stale = 460 if annual else 150
        if (filed - period).days > stale:
            continue
        values, evidence = {}, {}

        def fact(tag, duration=False, rows=rows, annual=annual):
            candidates = rows.loc[rows.concept.eq(tag)].copy()
            if duration:
                candidates["days"] = (candidates.period_end - candidates.period_start).dt.days + 1
                expected = 365 if annual else 91
                candidates = candidates.loc[
                    (candidates.days - expected).abs() <= (45 if annual else 20)
                ]
                if not candidates.empty:
                    candidates = candidates.iloc[[(candidates.days - expected).abs().argmin()]]
            if candidates.empty:
                return None
            if candidates.value.nunique() != 1:
                return None
            return candidates.iloc[0]

        assets, cash = fact("Assets"), fact("CashAndCashEquivalentsAtCarryingValue")
        dc, dn = fact("LongTermDebtCurrent"), fact("LongTermDebtNoncurrent")
        income = fact("OperatingIncomeLoss", True)
        revenue = next(
            (
                x
                for tag in (
                    "RevenueFromContractWithCustomerExcludingAssessedTax",
                    "Revenues",
                    "SalesRevenueNet",
                )
                if (x := fact(tag, True)) is not None
            ),
            None,
        )
        if assets is not None and assets.value > 0:
            if cash is not None and cash.value >= 0:
                values[FIELDS[0]] = float(cash.value / assets.value)
            if dc is not None and dn is not None and min(dc.value, dn.value) >= 0:
                values[FIELDS[1]] = float((dc.value + dn.value) / assets.value)
        if revenue is not None and income is not None and revenue.value > 0:
            if revenue.period_start == income.period_start:
                values[FIELDS[2]] = float(income.value / revenue.value)
        if revenue is not None:
            duration = int((revenue.period_end - revenue.period_start).days + 1)
            key = (cik, str(revenue.fiscal_period))
            past_revenue.setdefault(key, []).append(
                (
                    filed,
                    period,
                    duration,
                    float(revenue.value),
                    str(accession),
                    str(revenue.concept),
                )
            )
        for name in values:
            evidence[name] = {
                "accession": str(accession),
                "filed_at": str(filed.date()),
                "period_end": str(period.date()),
                "available_at": cutoff,
                "unit": "ratio",
                "clock": "filed_date_plus_one_exchange_session_assumption",
            }
        events.append(
            {
                "cik": cik,
                "accession": str(accession),
                "filed": filed,
                "period": period,
                "available_at": cutoff,
                "stale_days": stale,
                "values": values,
                "evidence": evidence,
                "revenue": revenue,
            }
        )
    for event in events:
        revenue = event.pop("revenue")
        if revenue is None:
            continue
        days = int((revenue.period_end - revenue.period_start).days + 1)
        candidates = [
            r
            for r in past_revenue[(event["cik"], str(revenue.fiscal_period))]
            if r[0] < event["filed"]
            and 300 <= (event["period"] - r[1]).days <= 430
            and abs(days - r[2]) <= 20
            and r[5] == str(revenue.concept)
        ]
        if candidates:
            prior = max(candidates, key=lambda r: (r[1], r[0]))
            change = signed_change(float(revenue.value), prior[3])
            if np.isfinite(change):
                event["values"][FIELDS[3]] = change
                event["evidence"][FIELDS[3]] = {
                    "accession": event["accession"],
                    "prior_accession": prior[4],
                    "filed_at": str(event["filed"].date()),
                    "prior_filed_at": str(prior[0].date()),
                    "period_end": str(event["period"].date()),
                    "available_at": event["available_at"],
                    "unit": "signed_fraction_of_absolute_prior",
                    "concept": str(revenue.concept),
                    "prior_concept": prior[5],
                    "comparison_basis": "same_concept_and_comparable_duration_as_reported",
                }
    return sorted(events, key=lambda e: (e["available_at"], e["accession"]))


class FactBook:
    def __init__(self, project: Path, issuer_ids, sessions, clock):
        self.issuer_ids, self.sessions, self.clock = tuple(issuer_ids), sessions, clock
        ciks = [s.split(":", 1)[-1].zfill(10) for s in issuer_ids]
        source = (
            project
            / "data/processed/fundamentals"
            / "company_response_v3_original_cohort_sec_prefix_2010_2018.parquet"
        )
        # Predicate filtering precedes conversion; 2021 and later source rows are never decoded.
        frame = pd.read_parquet(
            source,
            filters=[
                ("filed_at", "<=", pd.Timestamp(sessions[-1])),
                ("cik", "in", ciks),
                ("concept", "in", list(TAGS)),
            ],
        )
        self.events = accession_events(frame, clock)
        self.source_rows = len(frame)
        self.records = {}
        for event in self.events:
            for name, value in event["values"].items():
                self.records.setdefault((event["cik"], name), []).append(
                    (event["available_at"], value, event["stale_days"], event["evidence"][name])
                )
        self.same_clock_conflicts = 0
        for key, records in self.records.items():
            by_time = {}
            for record in records:
                by_time.setdefault(record[0], []).append(record)
            resolved = []
            for timestamp, group in sorted(by_time.items()):
                if len({r[1] for r in group}) > 1:
                    self.same_clock_conflicts += 1
                    resolved.append(
                        (
                            timestamp,
                            np.nan,
                            0,
                            {
                                "reason": "conflicting_accessions_without_acceptance_order",
                                "accessions": [r[3]["accession"] for r in group],
                            },
                        )
                    )
                else:
                    resolved.append(group[-1])
            self.records[key] = resolved
        self.times = {key: np.array([r[0] for r in rows]) for key, rows in self.records.items()}

    def at_issue(self, issue: int):
        cutoff = int(pd.Timestamp(self.clock.issue(self.sessions[issue])).value)
        n = len(self.issuer_ids)
        values, observed = np.zeros((n, 4), np.float32), np.zeros((n, 4), bool)
        age = np.full((n, 4), 999, np.float32)
        evidence = [[None] * 4 for _ in range(n)]
        for i, issuer in enumerate(self.issuer_ids):
            cik = issuer.split(":", 1)[-1].zfill(10)
            for j, name in enumerate(FIELDS):
                key = (cik, name)
                if key not in self.records:
                    continue
                position = int(np.searchsorted(self.times[key], cutoff, side="right")) - 1
                if position < 0:
                    continue
                released, value, stale, item = self.records[key][position]
                days = max(0, int((cutoff - released) // 86_400_000_000_000))
                evidence[i][j], age[i, j] = item, days
                values[i, j] = value if days <= stale and np.isfinite(value) else 0
                observed[i, j] = days <= stale and np.isfinite(value)
        return values, observed, age, evidence
