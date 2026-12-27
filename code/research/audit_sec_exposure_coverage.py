"""Bounded audit of existing SEC archives; no acquisition, model inputs, or NLP claims."""

from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path

import pandas as pd

from worldline_models.revision.data import file_hash, write_json

PATTERNS = {
    "floating_rate_terms": r"VariableRate|FloatingRate",
    "debt_maturity_terms": r"Debt.*Matur|Debt.*Repayment|Debt.*Years|Debt.*YearOne",
    "interest_rate_derivatives": r"InterestRate.*Swap|Swap.*InterestRate|InterestRate.*Hedg",
    "broader_derivatives": r"Derivative|Hedging|CashFlowHedge",
    "cash_balances": r"^CashAndCashEquivalentsAtCarryingValue$|ShortTermInvestments",
    "interest_cost": r"InterestExpense|InterestPaid",
}


def audit(root: Path, output: Path, count: int = 25) -> dict:
    source = root / "data/processed/fundamentals/companyfacts.parquet"
    mapping = pd.read_parquet(source, columns=["ticker", "cik"])
    selected = mapping.drop_duplicates("cik").sort_values("ticker").head(count)
    archive = root / "data/raw/fundamentals/sec_companyfacts/2026-08-29"
    rows, filings, sources = [], [], []
    for issuer in selected.itertuples(index=False):
        path = archive / f"CIK{issuer.cik}.json.gz"
        if not path.exists():
            sources.append({"ticker": issuer.ticker, "status": "missing_archive"})
            continue
        with gzip.open(path, "rt") as handle:
            raw = json.load(handle)
        sources.append(
            {
                "ticker": issuer.ticker,
                "cik": issuer.cik,
                "path": str(path),
                "sha256": file_hash(path),
                "status": "read",
            }
        )
        seen_filings = {}
        matched = {family: [] for family in PATTERNS}
        for taxonomy, concepts in raw.get("facts", {}).items():
            for concept, fact in concepts.items():
                families = [
                    family
                    for family, pattern in PATTERNS.items()
                    if re.search(pattern, concept, flags=re.IGNORECASE)
                ]
                for unit, observations in fact.get("units", {}).items():
                    for observation in observations:
                        filed = observation.get("filed")
                        accession = observation.get("accn")
                        if (
                            filed
                            and accession
                            and observation.get("form") in {"10-K", "10-K/A"}
                        ):
                            seen_filings[(accession, filed)] = observation["form"]
                        for family in families:
                            if filed and accession:
                                matched[family].append(
                                    {
                                        "ticker": issuer.ticker,
                                        "cik": issuer.cik,
                                        "family": family,
                                        "taxonomy": taxonomy,
                                        "concept": concept,
                                        "unit": unit,
                                        "filed_at": filed,
                                        "accession": accession,
                                        "period_end": observation.get("end"),
                                        "form": observation.get("form"),
                                        "value": observation.get("val"),
                                    }
                                )
        for family, observations in matched.items():
            unique = pd.DataFrame(observations)
            if not unique.empty:
                unique = unique.drop_duplicates(
                    ["concept", "unit", "accession", "period_end", "value"]
                )
                rows.extend(unique.to_dict(orient="records"))
        for cutoff in ("2018-12-31", "2020-12-31", "2023-12-31"):
            eligible = [
                (accession, filed, form)
                for (accession, filed), form in seen_filings.items()
                if filed <= cutoff and form == "10-K"
            ]
            latest = max(eligible, key=lambda r: (r[1], r[0])) if eligible else None
            filings.append(
                {
                    "ticker": issuer.ticker,
                    "cik": issuer.cik,
                    "cutoff": cutoff,
                    "accession": latest[0] if latest else None,
                    "filed_at": latest[1] if latest else None,
                    "status": "original_text_not_reviewed"
                    if latest
                    else "no_eligible_10K_in_archive",
                }
            )
    output.mkdir(parents=True, exist_ok=True)
    observations = pd.DataFrame(rows)
    observations.to_parquet(output / "candidate_facts.parquet", index=False)
    pd.DataFrame(filings).to_csv(
        output / "original_filing_review_queue.csv", index=False
    )
    coverage = []
    for issuer in selected.itertuples(index=False):
        for family in PATTERNS:
            subset = observations.loc[
                (observations.ticker == issuer.ticker) & (observations.family == family)
            ]
            fit = subset.loc[subset.filed_at <= "2018-12-31"]
            coverage.append(
                {
                    "ticker": issuer.ticker,
                    "family": family,
                    "concepts_all": subset.concept.nunique(),
                    "fit_period_concepts": fit.concept.nunique(),
                    "fit_period_accessions": fit.accession.nunique(),
                    "units": ",".join(sorted(subset.unit.unique())),
                }
            )
    cover = pd.DataFrame(coverage)
    cover.to_csv(output / "coverage.csv", index=False)
    summary = (
        cover.assign(has_fit_concept=cover.fit_period_concepts > 0)
        .groupby("family")["has_fit_concept"]
        .sum()
        .to_dict()
    )
    result = {
        "selection": "First 25 alphabetically by ticker after deduplicating current-panel CIKs; no return ranking",
        "issuers": selected.ticker.tolist(),
        "source_mapping_sha256": file_hash(source),
        "archive_sources": sources,
        "candidate_match_rules": PATTERNS,
        "issuers_with_candidate_facts_filed_by_2018": summary,
        "limitations": [
            "Keyword matches are candidate tags, not semantically validated exposure variables.",
            "Numeric CompanyFacts archives do not establish original narrative/footnote coverage.",
            "A filed date lacks exact acceptance or first-dissemination time.",
            "The current-panel convenience sample does not repair historical survivorship bias.",
            "CompanyFacts may omit company-specific dimensional facts; a missing match is not evidence of no exposure.",
            "No new data downloaded and no candidate fact entered the ETF experiment.",
            "Original-filing review, taxonomy mapping, contract netting, maturities and extraction validation remain required.",
        ],
    }
    write_json(output / "manifest.json", result)
    lines = [
        "# Cached SEC exposure feasibility audit",
        "",
        "25 issuers selected alphabetically by ticker after CIK deduplication. "
        "This audits existing structured archives, not original disclosure text.",
        "",
        "| Candidate family | Issuers with at least one tag filed by 2018 |",
        "|---|---:|",
    ]
    lines.extend(f"| {name} | {number}/25 |" for name, number in summary.items())
    lines.extend(
        [
            "",
            "The original-filing review queue records available 10-K accessions at "
            "three historical cutoffs. These filings have not been text-reviewed by this script.",
            "",
        ]
    )
    lines.extend(f"- {limitation}" for limitation in result["limitations"])
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return {
        "output": str(output),
        "coverage": summary,
        "candidate_fact_rows": len(observations),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            audit(Path(args.project_root).resolve(), Path(args.output)), indent=2
        )
    )
