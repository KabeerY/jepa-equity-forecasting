import numpy as np
import pytest

from worldline_models.response_v2.windows import (
    CapitalStep,
    ClaimMark,
    DistributedClaim,
    capital_path,
)


def test_continuing_parent_cannot_silently_drop_legacy_successor_fields():
    with pytest.raises(ValueError, match="explicit_distributed_claim"):
        capital_path(81.87, [CapitalStep(74.19, successor_ratio=0.25, successor_close=32.35)])


def test_distributed_shares_stay_in_position_while_parent_keeps_trading():
    steps = [
        CapitalStep(
            74,
            distributions=(DistributedClaim("CHILD", 0.25, "spin_fixture"),),
            claim_marks=(ClaimMark("CHILD", 32),),
        ),
        CapitalStep(75, claim_marks=(ClaimMark("CHILD", 36),)),
        CapitalStep(76, claim_marks=(ClaimMark("CHILD", 18, split_ratio=2),)),
    ]
    np.testing.assert_array_equal(capital_path(82, steps), [82, 84, 85])


def test_missing_first_or_later_child_mark_is_unresolved():
    first = CapitalStep(
        74,
        distributions=(DistributedClaim("CHILD", 0.25, "spin_fixture"),),
        claim_marks=(ClaimMark("CHILD", 32),),
    )
    with pytest.raises(ValueError, match="unresolved_distributed_claim"):
        capital_path(82, [CapitalStep(74, distributions=first.distributions)])
    with pytest.raises(ValueError, match="unresolved_distributed_claim"):
        capital_path(82, [first, CapitalStep(75)])


def test_child_cash_exit_is_carried_without_reinvesting_in_parent():
    steps = [
        CapitalStep(
            74,
            distributions=(DistributedClaim("CHILD", 0.25, "spin_fixture"),),
            claim_marks=(ClaimMark("CHILD", 32),),
        ),
        CapitalStep(75, claim_marks=(ClaimMark("CHILD", None, terminal_cash=40),)),
        CapitalStep(80),
    ]
    np.testing.assert_array_equal(capital_path(82, steps), [82, 85, 90])


def test_quotes_for_children_not_received_in_this_position_do_not_create_holdings():
    np.testing.assert_array_equal(
        capital_path(100, [CapitalStep(101, claim_marks=(ClaimMark("UNHELD", 99999),))]),
        [101],
    )


def test_parent_terminal_values_entire_original_position_then_carries_cash():
    steps = [
        CapitalStep(
            74,
            distributions=(DistributedClaim("CHILD", 0.25, "spin_fixture"),),
            claim_marks=(ClaimMark("CHILD", 32),),
        ),
        CapitalStep(None, terminal_cash=90, claim_marks=(ClaimMark("CHILD", 40),)),
        CapitalStep(None),
    ]
    np.testing.assert_array_equal(capital_path(82, steps), [82, 100, 100])


def test_duplicate_distribution_and_unknown_action_are_rejected():
    step = CapitalStep(
        74,
        distributions=(DistributedClaim("CHILD", 0.25, "spin_fixture"),),
        claim_marks=(ClaimMark("CHILD", 32),),
    )
    with pytest.raises(ValueError, match="repeated_distribution"):
        capital_path(82, [step, step])
    with pytest.raises(ValueError, match="unresolved_corporate_action"):
        capital_path(82, [CapitalStep(74, unresolved_action_reason="unclassified_spin")])
