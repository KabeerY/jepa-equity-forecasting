from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from worldline_models.response_v2.baselines import issue_baseline
from worldline_models.response_v2.cohort import select_verified
from worldline_models.response_v2.ledger import ObservationLedger
from worldline_models.response_v2.metrics import ensemble_crps
from worldline_models.response_v2.receipts import ReceiptStore
from worldline_models.response_v2.runner import fixture_ledger
from worldline_models.response_v2.schema import Observation, timestamp
from worldline_models.response_v2.windows import CapitalStep, SessionClock, build_case, capital_path


@pytest.fixture(scope="module")
def fixture():
    clock = SessionClock()
    ledger, prices = fixture_ledger(clock)
    return clock, ledger, prices


def test_friday_unknown_start_and_same_target(fixture):
    clock, ledger, _ = fixture
    initial = build_case(clock, ledger, "FIXTURE_ACTIVE", "2024-03-11", 1, lead=1)
    revised = build_case(clock, ledger, "FIXTURE_ACTIVE", "2024-03-11", 1)
    assert initial.issue_session == "2024-03-08"
    assert initial.target_id == revised.target_id
    assert initial.reference_price is None and revised.reference_price is not None
    assert initial.issue_at.endswith("23:00:00+00:00")  # Before US DST switch.
    assert revised.issue_at.endswith("22:00:00+00:00")
    receipt, _ = issue_baseline(initial, ledger, clock)
    assert receipt.to_dict()["equivalent_value"] is None


def test_future_mutation_cannot_change_initial_output(fixture):
    clock, ledger, _ = fixture
    case = build_case(clock, ledger, "FIXTURE_ACTIVE", "2024-03-11", 1, lead=1)
    changed = ObservationLedger(
        [
            replace(row, value=row.value * 50, source_hash="changed_future")
            if row.session >= "2024-03-11"
            else row
            for row in ledger._records
        ]
    )
    altered = build_case(clock, changed, "FIXTURE_ACTIVE", "2024-03-11", 1, lead=1)
    first = issue_baseline(case, ledger, clock)[0].to_dict()
    second = issue_baseline(altered, changed, clock)[0].to_dict()
    assert first == second
    # A changed admitted observation must be detectable, unlike a blanket constant stub.
    admitted = ObservationLedger(
        [
            replace(row, value=row.value * 1.1) if row.session == "2024-03-08" else row
            for row in ledger._records
        ]
    )
    assert (
        build_case(clock, admitted, "FIXTURE_ACTIVE", "2024-03-11", 1, 1).snapshot_hash
        != case.snapshot_hash
    )


def test_late_bar_and_ipo_abstain(fixture):
    clock, ledger, _ = fixture
    with pytest.raises(ValueError, match="unavailable_close"):
        build_case(clock, ledger, "FIXTURE_LATE", "2024-03-11", 1)
    case = build_case(clock, ledger, "FIXTURE_IPO", "2024-03-11", 1)
    with pytest.raises(ValueError, match="cold_start"):
        issue_baseline(case, ledger, clock)


def test_receipt_snapshot_includes_known_actions_and_rejects_stale_case(fixture):
    clock, ledger, _ = fixture
    case = build_case(clock, ledger, "FIXTURE_SPLIT", "2024-03-11", 1)
    changed = ObservationLedger(
        [
            replace(row, value=2, source_hash="corrected_split")
            if row.security_id == "FIXTURE_SPLIT" and row.field == "share_multiplier"
            else row
            for row in ledger._records
        ]
    )
    corrected = build_case(clock, changed, "FIXTURE_SPLIT", "2024-03-11", 1)
    assert corrected.snapshot_hash != case.snapshot_hash
    with pytest.raises(ValueError, match="snapshot"):
        issue_baseline(case, changed, clock)
    assert (
        issue_baseline(case, ledger, clock)[0].to_dict()
        != issue_baseline(corrected, changed, clock)[0].to_dict()
    )
    future_action = Observation(
        "FIXTURE_SPLIT",
        "share_multiplier",
        "2024-03-18",
        3,
        clock.close("2024-03-18"),
        clock.issue("2024-03-18"),
        "future_split",
        "fixture_v1",
    )
    future = ObservationLedger([*ledger._records, future_action])
    assert issue_baseline(case, future, clock)[0].to_dict() == (
        issue_baseline(case, ledger, clock)[0].to_dict()
    )


def test_lead_one_refuses_adjusted_history_even_without_reference_price(fixture):
    clock, ledger, _ = fixture
    changed = ObservationLedger(
        [
            replace(row, price_basis="vendor_split_adjusted")
            if row.security_id == "FIXTURE_ACTIVE" and row.session == "2024-03-07"
            else row
            for row in ledger._records
        ]
    )
    case = build_case(clock, changed, "FIXTURE_ACTIVE", "2024-03-11", 1, lead=1)
    assert case.reference_price is None
    with pytest.raises(ValueError, match="adjusted_quote"):
        issue_baseline(case, changed, clock)


@pytest.mark.parametrize("multiplier", [None, 0, -1])
def test_missing_or_invalid_split_is_not_filled_with_no_action(fixture, multiplier):
    clock, ledger, _ = fixture
    changed = ObservationLedger(
        [
            replace(row, value=multiplier, missing_reason="unverified_action")
            if row.security_id == "FIXTURE_SPLIT" and row.field == "share_multiplier"
            else row
            for row in ledger._records
        ]
    )
    case = build_case(clock, changed, "FIXTURE_SPLIT", "2024-03-11", 1)
    with pytest.raises(ValueError, match="share_action"):
        issue_baseline(case, changed, clock)


@pytest.mark.parametrize("close", [0, -5])
def test_historical_zero_or_negative_quote_requires_explicit_terminal(fixture, close):
    clock, ledger, _ = fixture
    changed = ObservationLedger(
        [
            replace(row, value=close)
            if row.security_id == "FIXTURE_ACTIVE" and row.session == "2024-03-07"
            else row
            for row in ledger._records
        ]
    )
    case = build_case(clock, changed, "FIXTURE_ACTIVE", "2024-03-11", 1, lead=1)
    with pytest.raises(ValueError, match="terminal_ledger"):
        issue_baseline(case, changed, clock)


def test_holiday_early_close_reserved_year(fixture):
    clock, ledger, _ = fixture
    assert clock.shift("2024-07-03", 1) == "2024-07-05"
    assert clock.close("2024-07-03").endswith("17:00:00+00:00")
    with pytest.raises(ValueError, match="not_exchange_session"):
        clock.shift("2024-07-04", 1)
    with pytest.raises(ValueError, match="reserved_2021"):
        build_case(clock, ledger, "FIXTURE_ACTIVE", "2020-12-31", 1)


def test_asof_revision_does_not_backfill():
    first = Observation(
        "A",
        "cash",
        "2024-01-01",
        10,
        "2024-02-01T22:00:00Z",
        "2024-02-01T23:00:00Z",
        "one",
        "first",
    )
    later = replace(first, value=20, available_at="2024-03-01T23:00:00Z", vintage="amendment")
    ledger = ObservationLedger([later, first])
    assert ledger.asof("2024-02-02T00:00:00Z", ["A"], ["cash"])[0].value == 10
    assert ledger.asof("2024-03-02T00:00:00Z", ["A"], ["cash"])[0].value == 20
    with pytest.raises(ValueError, match="duplicate"):
        ObservationLedger([first, first])
    with pytest.raises(ValueError, match="timezone"):
        timestamp("2024-02-02T00:00:00")


def test_reserved_observations_never_enter_new_ledger_hash():
    reserved = Observation(
        "A",
        "close",
        "2021-06-01",
        100,
        "2021-06-01T20:00:00Z",
        "2021-06-01T21:00:00Z",
        "fixture",
        "v1",
    )
    ledger = ObservationLedger([reserved])
    assert ledger.asof("2022-06-01T22:00:00Z", ["A"], ["close"]) == ()
    assert ledger.snapshot_hash("2022-06-01T22:00:00Z", ["A"], ["close"]) == (
        ObservationLedger([]).snapshot_hash("2022-06-01T22:00:00Z", ["A"], ["close"])
    )


@pytest.mark.parametrize(
    "steps,expected",
    [
        ([CapitalStep(50, split_ratio=2)], [100]),
        ([CapitalStep(99, ordinary_dividend=1)], [99]),
        ([CapitalStep(None, terminal_cash=120), CapitalStep(500)], [120, 120]),
        ([CapitalStep(None, terminal_cash=10, successor_ratio=2, successor_close=30)], [70]),
        ([CapitalStep(None, terminal_cash=0), CapitalStep(500)], [0, 0]),
    ],
)
def test_original_share_actions(steps, expected):
    np.testing.assert_allclose(capital_path(100, steps), expected, rtol=0, atol=1e-12)


def test_unresolved_and_adjusted_quotes_are_rejected():
    with pytest.raises(ValueError, match="verified_terminal"):
        capital_path(100, [CapitalStep(0)])
    with pytest.raises(ValueError, match="unresolved_active_bar"):
        capital_path(100, [CapitalStep(None)])
    with pytest.raises(ValueError, match="successor"):
        capital_path(100, [CapitalStep(None, terminal_cash=10, successor_ratio=2)])
    with pytest.raises(ValueError, match="already adjusted"):
        capital_path(100, [CapitalStep(50, split_ratio=2, price_basis="vendor_split_adjusted")])


def test_receipt_immutable_maturity_and_tamper(fixture, tmp_path):
    clock, ledger, _ = fixture
    case = build_case(clock, ledger, "FIXTURE_ACTIVE", "2024-03-08", 1)
    receipt = issue_baseline(case, ledger, clock)[0]
    store = ReceiptStore(tmp_path)
    issued = store.issue(receipt)
    assert store.issue(receipt) == store.get(issued["receipt_id"])
    with pytest.raises(ValueError, match="not_matured"):
        store.mature(
            issued["receipt_id"],
            now=case.issue_at,
            value=0.1,
            source_hash="source",
            outcome_available_at=case.maturity_at,
        )
    store.mature(
        issued["receipt_id"],
        now=case.maturity_at,
        value=0.1,
        source_hash="source",
        outcome_available_at=case.maturity_at,
    )
    with pytest.raises(ValueError, match="rewrite"):
        store.mature(
            issued["receipt_id"],
            now=case.maturity_at,
            value=0.2,
            source_hash="source",
            outcome_available_at=case.maturity_at,
        )
    import json

    path = Path(tmp_path) / "issued" / (issued["receipt_id"] + ".json")
    issued["equivalent_value"]["median"] = -100
    path.write_text(json.dumps(issued))
    with pytest.raises(ValueError, match="hash mismatch"):
        store.get(issued["receipt_id"])


def test_ensemble_score_against_hand_pair_sum():
    x = np.array([[0.0, 1.0, 3.0]])
    y = np.array([2.0])
    pairs = np.abs(x[..., :, None] - x[..., None, :]).sum()
    assert ensemble_crps(x, y)[0] == pytest.approx(np.abs(x - 2).mean() - pairs / 18)
    assert ensemble_crps(x, y, fair=True)[0] == pytest.approx(np.abs(x - 2).mean() - pairs / 12)


def test_cohort_sampling_has_no_outcome_key():
    records = [
        {
            "security_id": f"CUSIP:{i:09d}",
            "status": "verified_eligible",
            "formation_evidence": "original dated filing",
            "later_survived": i % 2,
        }
        for i in range(40)
    ]
    expected = {row["security_id"] for row in records}
    first = select_verified(records, "fixed", expected_security_ids=expected)
    for row in records:
        row["later_survived"] = not row["later_survived"]
    assert first == select_verified(
        list(reversed(records)), "fixed", expected_security_ids=expected
    )
    assert len(first) == 32
    with pytest.raises(ValueError, match="below_16"):
        select_verified(
            records[:10],
            "fixed",
            expected_security_ids={row["security_id"] for row in records[:10]},
        )


def test_cohort_cannot_freeze_easy_names_while_original_claims_are_pending():
    records = [
        {
            "security_id": f"CUSIP:{i:09d}",
            "status": "verified_eligible" if i < 16 else "pending",
            "formation_evidence": "dated fixture evidence",
        }
        for i in range(39)
    ]
    records.extend(
        {"security_id": f"CUSIP:{i:09d}", "status": "excluded", "reason": "foreign_or_ADR"}
        for i in range(39, 43)
    )
    expected = {row["security_id"] for row in records}
    with pytest.raises(ValueError, match="unadjudicated"):
        select_verified(records, "fixed", expected_security_ids=expected)
    with pytest.raises(ValueError, match="incomplete"):
        select_verified(records[:16], "fixed", expected_security_ids=expected)
