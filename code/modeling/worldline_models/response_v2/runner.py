"""Build the E0 evidence packet and a fixture-backed vertical slice, with no market fit."""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .anchor_preflight import run_anchor_controls
from .audit import audit_sources, file_hash
from .baselines import issue_baseline
from .ledger import ObservationLedger
from .metrics import scorecard
from .receipts import ReceiptStore
from .schema import Observation, digest, timestamp
from .windows import CapitalStep, SessionClock, build_case, capital_path


def fixture_ledger(clock: SessionClock) -> tuple[ObservationLedger, dict]:
    sessions = clock.span("2022-01-03", "2024-12-31")
    generator = np.random.default_rng(61111001)
    base = 100 * np.exp(np.cumsum(generator.normal(0, 0.006, len(sessions))))
    records, prices = [], {}
    for name in (
        "FIXTURE_ACTIVE",
        "FIXTURE_SPLIT",
        "FIXTURE_EXIT",
        "FIXTURE_STOCK_EXIT",
        "FIXTURE_ZERO",
        "FIXTURE_DIVIDEND",
        "FIXTURE_LATE",
        "FIXTURE_IPO",
    ):
        values = dict(zip(sessions, base, strict=True))
        if name == "FIXTURE_SPLIT":
            values = {
                day: value / (3 if day >= "2024-02-26" else 1) for day, value in values.items()
            }
        if name == "FIXTURE_DIVIDEND":
            values["2024-03-13"], values["2024-03-14"] = 100.0, 99.0
        if name == "FIXTURE_ZERO":
            values["2024-03-13"] = 100.0
        if name == "FIXTURE_IPO":
            values = {day: value for day, value in values.items() if day >= "2024-03-01"}
        for day, value in values.items():
            if (
                name in ("FIXTURE_EXIT", "FIXTURE_STOCK_EXIT", "FIXTURE_ZERO")
                and day >= "2024-03-14"
            ):
                continue
            available = timestamp(clock.close(day)) + timedelta(minutes=30)
            if name == "FIXTURE_LATE" and day == "2024-03-11":
                available = timestamp(clock.issue(day)) + timedelta(hours=1)
            row = {"security": name, "day": day, "close": float(value), "kind": "synthetic_fixture"}
            records.append(
                Observation(
                    name,
                    "close",
                    day,
                    float(value),
                    clock.close(day),
                    available.isoformat(),
                    digest(row),
                    "fixture_v1",
                )
            )
            if name == "FIXTURE_SPLIT" and day == "2024-02-26":
                records.append(
                    Observation(
                        name,
                        "share_multiplier",
                        day,
                        3.0,
                        clock.close(day),
                        available.isoformat(),
                        digest({"fixture_split": 3}),
                        "fixture_v1",
                    )
                )
        prices[name] = values
    return ObservationLedger(records), prices


def fixture_steps(clock: SessionClock, prices: dict, name: str, start: str, horizon: int) -> list:
    days = [clock.shift(start, step) for step in range(1, horizon + 1)]
    steps = []
    for day in days:
        if name == "FIXTURE_EXIT" and day >= "2024-03-14":
            steps.append(CapitalStep(None, terminal_cash=120.0))
        elif name == "FIXTURE_STOCK_EXIT" and day >= "2024-03-14":
            steps.append(
                CapitalStep(None, terminal_cash=10.0, successor_ratio=2.0, successor_close=30.0)
            )
        elif name == "FIXTURE_ZERO" and day >= "2024-03-14":
            steps.append(CapitalStep(None, terminal_cash=0.0))
        else:
            steps.append(
                CapitalStep(
                    prices[name][day],
                    split_ratio=3.0 if name == "FIXTURE_SPLIT" and day == "2024-02-26" else 1.0,
                    ordinary_dividend=1.0
                    if name == "FIXTURE_DIVIDEND" and day == "2024-03-14"
                    else 0,
                )
            )
    return steps


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run(project: Path, output: Path, profile: bool = False) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    clock = SessionClock()
    audit = audit_sources(project)
    write_json(output / "source_audit.json", audit)
    write_json(output / "roster.json", audit["roster"])
    write_json(output / "rights_manifest.json", audit["rights"])
    ledger, prices = fixture_ledger(clock)
    store = ReceiptStore(output / "receipts")
    specification = [
        ("active_1", "FIXTURE_ACTIVE", "2024-03-08", 1, 0),
        ("active_5", "FIXTURE_ACTIVE", "2024-03-08", 5, 0),
        ("active_20", "FIXTURE_ACTIVE", "2024-03-08", 20, 0),
        ("friday_initial", "FIXTURE_ACTIVE", "2024-03-11", 1, 1),
        ("monday_revision", "FIXTURE_ACTIVE", "2024-03-11", 1, 0),
        ("three_for_one_split", "FIXTURE_SPLIT", "2024-02-23", 1, 0),
        ("cash_exit", "FIXTURE_EXIT", "2024-03-13", 5, 0),
        ("stock_cash_exit", "FIXTURE_STOCK_EXIT", "2024-03-13", 5, 0),
        ("absorbing_zero", "FIXTURE_ZERO", "2024-03-13", 1, 0),
        ("cash_dividend_excluded", "FIXTURE_DIVIDEND", "2024-03-13", 1, 0),
        ("early_close_holiday", "FIXTURE_ACTIVE", "2024-07-03", 1, 0),
        ("late_bar", "FIXTURE_LATE", "2024-03-11", 1, 0),
        ("ipo_cold_start", "FIXTURE_IPO", "2024-03-11", 1, 0),
    ]
    traces, receipts = [], []
    for trace_id, name, start, horizon, lead in specification:
        try:
            case = build_case(clock, ledger, name, start, horizon, lead)
            receipt, _ = issue_baseline(case, ledger, clock)
            payload = store.issue(receipt)
            # A second issue must return the exact same receipt and values.
            assert store.issue(receipt) == payload
            steps = fixture_steps(clock, prices, name, start, horizon)
            reference = prices[name][start]  # Outcome side only; never supplied to lead one.
            realized = float(capital_path(reference, steps)[-1] / reference - 1)
            outcome = store.mature(
                payload["receipt_id"],
                now=case.maturity_at,
                value=realized,
                source_hash=digest([asdict(step) for step in steps]),
                outcome_available_at=case.maturity_at,
            )
            admitted = ledger.asof(case.issue_at, [name], ["close", "share_multiplier"])
            start_observation = next(
                row
                for row in ledger.asof(case.maturity_at, [name], ["close"])
                if row.session == start
            )
            traces.append(
                {
                    "trace_id": trace_id,
                    "status": "issued",
                    "receipt_id": payload["receipt_id"],
                    "case": asdict(case),
                    "evidence": "synthetic_fixture",
                    "input_count": len(admitted),
                    "latest_input_available_at": max(row.available_at for row in admitted),
                    "target_source_steps": [asdict(step) for step in steps],
                    "outcome_start_observation_not_issue_input": asdict(start_observation),
                    "realized_return": realized,
                    "outcome": outcome,
                    "formula": (
                        "One original share; apply splits; exclude ordinary dividends; "
                        "carry terminal cash thereafter"
                    ),
                }
            )
            receipts.append(payload)
        except ValueError as error:
            traces.append(
                {
                    "trace_id": trace_id,
                    "status": "unsupported",
                    "reason": str(error),
                    "evidence": "synthetic_fixture",
                }
            )
    write_json(output / "traced_cases.json", traces)

    scorecards = {}
    origins = clock.span("2024-04-01", "2024-05-31")
    for horizon in (1, 5, 20):
        predictions, targets = [], []
        for start in origins:
            case = build_case(clock, ledger, "FIXTURE_ACTIVE", start, horizon)
            _, draws = issue_baseline(case, ledger, clock)
            end = prices["FIXTURE_ACTIVE"][case.target_end]
            targets.append(end / prices["FIXTURE_ACTIVE"][start] - 1)
            predictions.append(draws)
        row = scorecard(np.asarray(predictions), np.asarray(targets))
        # Fixture-only fixed training scale, never normalize by evaluation outcomes.
        scale = 0.006 * horizon**0.5
        row.update(
            normalized_crps=row["crps"] / scale,
            frozen_fixture_scale=scale,
            evidence="synthetic_fixture",
            abstentions=0,
            inference_note="Software score check only; not financial performance",
        )
        scorecards[str(horizon)] = row
    write_json(output / "fixture_scorecards.json", scorecards)

    reference = project / "docs/research_examples/2026-11-11/anchor_teacher_audit/check.py"
    spec = importlib.util.spec_from_file_location("anchor_reference", reference)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    replay = module.run()
    saved = json.loads(reference.with_name("results.json").read_text())
    if replay != saved:
        raise AssertionError("Anchor audit replay differs")
    write_json(output / "anchor_audit_replay.json", replay)
    write_json(output / "anchor_fixed_controls.json", run_anchor_controls())

    if profile:
        from .training import check_mps_parity, profile_fixture

        write_json(
            output / "fixture_profiles.json",
            [profile_fixture(), profile_fixture(dates=8, assets=32)],
        )
        write_json(output / "mps_parity.json", check_mps_parity())
    report = {
        "schema_version": "response_v2.1",
        "run_id": "e0_2026-11-11",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "e0_financial_gate": "blocked",
        "software_groundwork": "fixture_evidence_generated",
        "evidence": "synthetic_fixture",
        "source_audit": {
            key: audit[key]
            for key in (
                "source_rows",
                "distinct_securities",
                "excluded_total",
                "pending_eligibility",
                "cache_symbol_matches_not_historical_identity_proof",
                "nonexcluded_wiki_candidate_matches_not_qualified",
                "unmatched_nonexcluded_ticker_hints",
                "verified_eligible_securities",
                "verified_eligible_fit_dates",
                "blockers",
            )
        },
        "traced_cases": len(traces),
        "issued_fixture_receipts": len(receipts),
        "unsupported_fixture_cases": [row for row in traces if row["status"] == "unsupported"],
        "historical_financial_forecasts": 0,
        "financial_training_runs": 0,
        "cloud_runs": 0,
        "anchor_audit_exact_replay": True,
        "real_factor_anchor_support": "not measured: entitlement/data gate unresolved",
        "source_hashes": {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "config_hashes": {
            p.name: file_hash(p)
            for p in sorted((project / "config/modeling/response_v2").glob("*.json"))
        },
        "scorecards": scorecards,
    }
    write_json(output / "report.json", report)
    write_json(
        output / "replay_catalog.json",
        {
            "evidence": "synthetic_fixture",
            "financial_status": "issuer_data_gate_blocked",
            "note": "Synthetic fixtures, not stock predictions or calibrated market ranges.",
            "receipts": [
                {
                    "receipt_id": r["receipt_id"],
                    "security_id": r["case"]["security_id"],
                    "issue_session": r["case"]["issue_session"],
                    "horizon": r["case"]["horizon"],
                    "lead": r["case"]["lead"],
                    "target_start": r["case"]["target_start"],
                }
                for r in receipts
            ],
            "scorecards": scorecards,
        },
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    output = args.output or args.project / "artifacts/research/response_v2/e0_2026-11-11"
    report = run(args.project, output, args.profile)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("scorecards", "source_hashes")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
