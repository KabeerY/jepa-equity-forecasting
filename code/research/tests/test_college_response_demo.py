"""Meaningful boundaries of the historical demonstration and its diagnostics."""

import importlib.util
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "college_demo", Path(__file__).parents[1] / "college_response_demo.py"
)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


@dataclass
class Params:
    intercept: torch.Tensor
    scale: torch.Tensor


class SimplePath:
    def paths(self, state, factors, residual, lead):
        return (
            state.intercept[:, None, :, None] + state.scale[:, None, :, None] * residual
        )[..., :20].clamp_min(-1)


def test_persistence_intervention_preserves_each_first_day_not_only_its_score():
    state = Params(torch.tensor([[0.02, -0.03]]), torch.tensor([[0.01, 0.02]]))
    residual = torch.linspace(-2, 2, 2 * 17 * 21).reshape(1, 17, 2, 21)
    original, one_day, anchored = demo.diagnostic_paths(
        SimplePath(), state, None, residual, torch.zeros(1, 2), torch.ones(1, 2) * 0.03
    )
    assert torch.equal(original[..., 0], one_day[..., 0])
    assert not torch.equal(original[..., 1:], one_day[..., 1:])
    assert not torch.equal(anchored, original)


def test_fixed_leg_portfolio_abstains_instead_of_reweighting():
    paths = np.zeros((7, 3, 20))
    weights = np.array([0.5, 0, -0.5])
    assert demo.portfolio_law(paths, weights, np.array([True, True, False])) is None
    assert demo.portfolio_law(paths, weights, np.array([True, False, True])) is not None


def test_signed_cash_spread_is_not_floored_at_minus_one():
    paths = np.zeros((7, 2, 20))
    paths[:, 0, 0] = -0.99
    paths[:, 1, 0] = 4
    law = demo.portfolio_law(paths, np.array([0.5, -0.5]), np.ones(2, bool))
    np.testing.assert_allclose(law[:, 0], -2.495)


@pytest.mark.parametrize(
    "asof", ["2015-12-31", "2016-06-30", "2021-05-03", "2018-04-02"]
)
def test_delivery_cannot_claim_selection_before_it_exists_or_use_reserve(asof):
    with pytest.raises(ValueError):
        demo.check_asof(asof, {"score": ["2017-01-01", "2018-03-27"]})


def test_actual_outcomes_cannot_be_attached_before_receipts_are_issued(tmp_path):
    with pytest.raises(ValueError, match="before loading"):
        demo.attach_outcomes(tmp_path, tmp_path, {"asof": "2017-01-03"})
