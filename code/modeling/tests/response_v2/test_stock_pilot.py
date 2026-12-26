import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from worldline_models.response_v2.stock_data import StockPanel, compile_stock_cases
from worldline_models.response_v2.stock_model import StockModel, fit_stock, stock_draws
from worldline_models.response_v2.windows import (
    CapitalStep,
    ClaimMark,
    DistributedClaim,
    SessionClock,
    capital_endpoint,
    capital_path,
)


def test_endpoint_does_not_need_unused_parent_or_child_prices():
    steps = [
        CapitalStep(
            None,
            distributions=(DistributedClaim("child", 0.25, "action"),),
            claim_marks=(ClaimMark("child", None),),
        ),
        CapitalStep(95, claim_marks=(ClaimMark("child", 40),)),
    ]
    assert capital_endpoint(100, steps) == 105
    with pytest.raises(ValueError):
        capital_path(100, steps)
    changed = [replace(steps[0], close=100000, claim_marks=(ClaimMark("child", 900000),)), steps[1]]
    assert capital_endpoint(100, changed) == 105


def test_endpoint_requires_conversion_marks_and_known_child_actions():
    start = CapitalStep(
        95,
        distributions=(DistributedClaim("child", 0.25, "action"),),
        claim_marks=(ClaimMark("child", None),),
    )
    with pytest.raises(ValueError, match="distributed_claim_mark"):
        capital_endpoint(
            100,
            [
                start,
                CapitalStep(None, terminal_cash=95, claim_marks=(ClaimMark("child", None),)),
                CapitalStep(None),
            ],
        )
    with pytest.raises(ValueError, match="distributed_claim_mark"):
        capital_endpoint(
            100,
            [
                replace(start, claim_marks=()),
                CapitalStep(95, claim_marks=(ClaimMark("child", 40),)),
            ],
        )


def test_endpoint_agrees_with_complete_paths_and_split_units():
    steps = [
        CapitalStep(50, split_ratio=2),
        CapitalStep(52),
        CapitalStep(None, terminal_cash=53),
        CapitalStep(None),
    ]
    assert capital_endpoint(100, steps) == capital_path(100, steps)[-1] == 106
    with pytest.raises(ValueError, match="already adjusted"):
        capital_endpoint(100, [CapitalStep(50, split_ratio=2, price_basis="split_adjusted")])


@pytest.fixture(scope="module")
def pilot_cases():
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[4]
    protocol = json.loads((root / "config/modeling/response_v2/stock_pilot.json").read_text())
    protocol = {
        **protocol,
        "end": "2017-03-31",
        "steps": 6,
        "warmup_steps": 2,
        "bar_lag_sessions": 0,
    }
    sessions = tuple(SessionClock().span("2013-05-01", protocol["end"]))
    rng = np.random.default_rng(55123)
    daily = rng.normal(0.0002, 0.013, (len(sessions), 3))
    close = 100 * np.cumprod(1 + daily, axis=0)
    price = np.stack([close, close * 1.01, close * 0.99, close, np.ones_like(close) * 100000], -1)
    panel = StockPanel(
        sessions,
        ("TEST_A", "TEST_B", "TEST_C"),
        ("ISSUER_A", "ISSUER_B", "ISSUER_C"),
        ("A", "B", "C"),
        price,
        np.ones(close.shape),
        np.array([True, True, False]),
        np.ones(close.shape, dtype=bool),
        {},
        {"evidence": "constructed_unit_test"},
    )
    return compile_stock_cases(panel, protocol)


def test_each_horizon_survives_independently_and_auxiliary_requires_a_path(pilot_cases):
    cases = pilot_cases
    t = cases.panel.sessions.index("2016-03-01")
    changed = copy.deepcopy(cases.panel)
    changed.prices[t + 5, 0] = np.nan
    other = compile_stock_cases(changed, cases.protocol)
    assert np.isfinite(other.targets[t, 0, 0])
    assert np.isnan(other.targets[t, 0, 1])
    assert np.isfinite(other.targets[t, 0, 2])
    assert not np.isfinite(other.future[t, 0]).all()
    assert other.targets[t, 0, 2] == cases.targets[t, 0, 2]


def test_future_and_heldout_mutation_do_not_change_prior_inputs_or_fit_transforms(pilot_cases):
    cases = pilot_cases
    t = cases.panel.sessions.index("2016-03-01")
    changed = copy.deepcopy(cases.panel)
    changed.prices[t + 1 :, :, :4] *= 3
    changed.prices[:, 2, :4] *= np.exp(np.arange(len(changed.sessions))[:, None] * 0.002)
    other = compile_stock_cases(changed, cases.protocol)
    assert cases.transforms == other.transforms
    for a, b in zip(
        cases.history(t, np.array([0, 1])), other.history(t, np.array([0, 1])), strict=True
    ):
        np.testing.assert_array_equal(a, b)
    first = cases.batch(3, 61111)
    second = other.batch(3, 61111)
    for a, b in zip(first[0], second[0], strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(first[1], second[1])


def test_lagged_data_cannot_enter_fitting_at_its_unavailable_boundary(pilot_cases):
    cases = pilot_cases
    protocol = {**cases.protocol, "bar_lag_sessions": 1}
    lagged = compile_stock_cases(cases.panel, protocol)
    t = cases.panel.sessions.index("2015-12-30")
    assert cases.valid_targets(t, "2015-12-31")[:, 0].all()
    assert not lagged.valid_targets(t, "2015-12-31")[:, 0].any()
    changed = copy.deepcopy(cases.panel)
    changed.prices[t + 1, :, :4] *= 2
    other = compile_stock_cases(changed, protocol)
    assert lagged.transforms == other.transforms


def test_stock_only_forecast_needs_no_factor_or_outcome_store(pilot_cases):
    inputs = copy.deepcopy(pilot_cases.input_view())
    t = inputs.panel.sessions.index("2016-03-01")
    assert not hasattr(inputs, "targets") and not hasattr(inputs, "future")
    model = StockModel("DIRECT")
    model.eval()
    first, _ = stock_draws(model, inputs, t, 0, count=16)
    inputs.panel.prices[t + 1 :] *= 23
    inputs.values[t + 1 :] *= 30
    inputs.daily_returns[t + 1 :] *= -13
    second, _ = stock_draws(model, inputs, t, 0, count=16)
    np.testing.assert_array_equal(first, second)
    inputs.values[t, 0, 0] += 0.1
    changed, _ = stock_draws(model, inputs, t, 0, count=16)
    assert not np.array_equal(first, changed)


def test_stock_jepa_resume_preserves_optimizer_teacher_and_next_forecast(pilot_cases, tmp_path):
    cases = pilot_cases
    identity = cases.content_hash()
    a, _ = fit_stock(cases, tmp_path / "whole", "JEPA", 61111, 0, identity)
    fit_stock(cases, tmp_path / "resumed", "JEPA", 61111, 0, identity, stop_after=3)
    b, _ = fit_stock(cases, tmp_path / "resumed", "JEPA", 61111, 0, identity)
    for name, value in a.state_dict().items():
        torch.testing.assert_close(value, b.state_dict()[name], rtol=0, atol=0)
    x = torch.load(tmp_path / "whole/last.pt", weights_only=False)
    y = torch.load(tmp_path / "resumed/last.pt", weights_only=False)
    assert x["records"] == y["records"] and x["calibration"] == y["calibration"]
    t = cases.panel.sessions.index("2016-03-01")
    np.testing.assert_array_equal(
        stock_draws(a, cases.input_view(), t, 0)[0], stock_draws(b, cases.input_view(), t, 0)[0]
    )


def test_shared_initialization_and_no_financial_gate_bypass(pilot_cases, tmp_path):
    states = []
    for arm in ("DIRECT", "FIXED", "JEPA"):
        torch.manual_seed(61111)
        states.append(StockModel(arm).state_dict())
    for key in states[0]:
        for state in states[1:]:
            torch.testing.assert_close(states[0][key], state[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="frozen ledger"):
        fit_stock(pilot_cases, tmp_path, "DIRECT", 61111, 0, "manually_authorized")
