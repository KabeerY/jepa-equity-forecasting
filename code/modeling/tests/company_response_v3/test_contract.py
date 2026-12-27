"""Scientific invariants of the new learner, rather than smoke-only shape assertions."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
import torch

from worldline_models.company_response_v3.facts import accession_events, signed_change
from worldline_models.company_response_v3.model import CompanyModel
from worldline_models.company_response_v3_1.model import CompanyModel as CompanyModelV31
from worldline_models.company_response_v3.objectives import fair_crps, joint_loss
from worldline_models.company_response_v3.teacher import (
    auxiliary_loss,
    canonical_directions,
    decoder_loss,
    packet_targets,
)
from worldline_models.response_v2.windows import SessionClock


@pytest.fixture
def inputs():
    torch.set_num_threads(1)
    torch.manual_seed(13)
    b, n = 2, 8
    stats = {
        "stock_center": [0] * 8,
        "stock_scale": [1] * 8,
        "market_center": [0] * 6,
        "market_scale": [1] * 6,
        "facts_center": [0] * 4,
        "facts_scale": [1] * 4,
        "factor_center": [0] * 3,
        "factor_scale": [0.01] * 3,
        "beta_correction_scale": [0.2] * 3,
        "return_unit": 0.01,
    }
    history = {
        "stock": torch.randn(b, n, 126, 8) * 0.01,
        "stock_observed": torch.ones(b, n, 126, 8, dtype=torch.bool),
        "stock_age": torch.zeros(b, n, 126, 8),
        "market": torch.randn(b, 126, 6) * 0.01,
        "market_observed": torch.ones(b, 126, 6, dtype=torch.bool),
        "market_age": torch.zeros(b, 126, 6),
        "facts": torch.zeros(b, n, 4),
        "facts_observed": torch.zeros(b, n, 4, dtype=torch.bool),
        "facts_age": torch.full((b, n, 4), 999.0),
        "beta": torch.ones(b, n, 3) * 0.4,
        "scale": torch.ones(b, n) * 0.01,
        "present": torch.ones(b, n, dtype=torch.bool),
        "fit_assets": torch.ones(b, n, dtype=torch.bool),
        "lead": torch.zeros(b),
    }
    factors = torch.randn(b, 20, 3) * 0.01
    daily = torch.einsum("btf,bnf->bnt", factors, history["beta"]) + torch.randn(b, n, 20) * 0.004
    labels = {
        "daily": daily,
        "factors": factors,
        "daily_valid": torch.ones_like(daily, dtype=torch.bool),
        "horizon_valid": torch.ones(b, n, 3, dtype=torch.bool),
        "returns": torch.cumprod(1 + daily, -1)[..., [0, 4, 19]] - 1,
    }
    return stats, history, labels


def test_same_initial_physical_response_and_finite_post_update(inputs):
    stats, history, _ = inputs
    model = CompanyModel(stats)
    state = model.encode(history)
    torch.testing.assert_close(state["beta"], history["beta"], rtol=0, atol=0)
    torch.testing.assert_close(state["scale"], history["scale"], rtol=0, atol=0)
    optimizer = torch.optim.AdamW(model.history_parameters(), lr=0.001)
    loss = (state["beta"] - 0.5).square().mean() + (state["scale"] - 0.02).square().mean()
    loss.backward()
    optimizer.step()
    updated = model.encode(history)
    assert not torch.equal(updated["beta"], state["beta"])
    assert torch.isfinite(updated["beta"]).all()
    assert torch.all(updated["scale"] <= 2 * history["scale"])


def test_auxiliary_has_no_gradient_to_online_packet_or_ema_teacher(inputs):
    stats, history, labels = inputs
    model = CompanyModel(stats, "EMA")
    target = packet_targets(model, labels, history["beta"])
    loss = auxiliary_loss(model, model.encode(history), target)
    loss.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.stock_tower.parameters()
    )
    assert all(p.grad is None for p in model.packet.parameters())
    assert all(p.grad is None for p in model.teacher.parameters())


def test_decoder_updates_packet_without_updating_history(inputs):
    stats, history, labels = inputs
    model = CompanyModel(stats, "EMA")
    target = packet_targets(model, labels, history["beta"])
    decoder_loss(model, target)[0].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.packet.parameters())
    assert all(p.grad is None for p in model.stock_tower.parameters())


def test_weak_factor_does_not_invent_a_third_direction(inputs):
    stats, history, labels = inputs
    labels["factors"][..., 2] = labels["factors"][..., 1]
    model = CompanyModel(stats)
    target = packet_targets(model, labels, history["beta"])
    assert (target["supported"].sum(-1) <= 2).all()
    assert target["supported"].sum() > 0
    labels["daily_valid"][:] = False
    labels["daily_valid"][..., :5] = True
    target = packet_targets(model, labels, history["beta"])
    assert not target["supported"].any()
    # One-day endpoints remain scoreable despite an unsupported slope packet.
    assert labels["horizon_valid"][..., 0].all()


def test_future_packet_mutation_cannot_change_serving_state(inputs):
    stats, history, labels = inputs
    model = CompanyModel(stats, "EMA").eval()
    initial = model.encode(history)
    labels["daily"][:] = 1e4
    packet_targets(model, labels, history["beta"])
    final = model.encode(history)
    for key in initial:
        torch.testing.assert_close(initial[key], final[key], rtol=0, atol=0)


@pytest.mark.parametrize("model_type", [CompanyModel, CompanyModelV31], ids=["v3", "v3_1"])
@pytest.mark.parametrize("lead", [1, 3])
@pytest.mark.parametrize("copy_packet", [False, True], ids=["view", "copy"])
def test_paired_lead_uses_same_forward_target(inputs, model_type, lead, copy_packet):
    stats, history, _ = inputs
    stats["factor_center"] = [0.002, -0.003, 0.001]
    model = model_type(stats)
    state = model.encode(history)
    factors = torch.randn(2, 4, lead + 20, 3) * 0.01
    residual = torch.randn(2, 4, 8, lead + 20)
    target_factors, target_residual = factors[..., lead:, :], residual[..., lead:]
    if copy_packet:
        target_factors, target_residual = target_factors.contiguous(), target_residual.contiguous()
    early = model.paths(state, factors, residual, lead=lead)
    conditional = model.paths(state, target_factors, target_residual, conditional=True)
    torch.testing.assert_close(early, conditional, rtol=0, atol=0)


def test_joint_query_withholds_missing_leg_and_allows_signed_loss(inputs):
    _, _, labels = inputs
    terminal = torch.randn(2, 5, 8, 3) * 0.05
    weights = np.zeros((1, 8))
    weights[0, :2] = [0.5, -0.5]
    labels["horizon_valid"][..., 0, :] = False
    loss = joint_loss(terminal, labels, weights, torch.ones(8, 3))
    assert loss == 0
    assert fair_crps(torch.tensor([[-1.0, 1.0]]), torch.tensor([0.0])).item() == 0


@pytest.mark.parametrize("model_type", [CompanyModel, CompanyModelV31], ids=["v3", "v3_1"])
@pytest.mark.parametrize("magnitude", [100, 1_000_000])
def test_issuer_siblings_excluded_from_peer_summary(inputs, model_type, magnitude):
    stats, history, _ = inputs
    history["issuer_group"] = torch.arange(8).repeat(2, 1)
    history["issuer_group"][:, 1] = 0
    model = model_type(stats, peers=True).eval()
    first = model.encode(history)["hidden"][:, 0].clone()
    changed = copy.deepcopy(history)
    changed["stock"][:, 1] *= magnitude
    second = model.encode(changed)["hidden"][:, 0]
    torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("model_type", [CompanyModel, CompanyModelV31], ids=["v3", "v3_1"])
@pytest.mark.parametrize("grouped", [False, True], ids=["security", "issuer"])
def test_peer_summary_excludes_unavailable_self_and_siblings(inputs, model_type, grouped):
    stats, history, _ = inputs
    history["fit_assets"][:, 2] = False
    history["present"][:, 3] = False
    excluded = [0, 2, 3]
    if grouped:
        history["issuer_group"] = torch.arange(8).repeat(2, 1)
        history["issuer_group"][:, 1] = 0
        excluded.append(1)
    model = model_type(stats, peers=True).eval()
    snapshots = []
    handle = model.peer_map.register_forward_pre_hook(
        lambda _module, args: snapshots.append(args[0].detach().clone())
    )
    changed = copy.deepcopy(history)
    changed["stock"][:, excluded] *= 1_000_000
    included = copy.deepcopy(history)
    included["stock"][:, 4] *= 100
    try:
        with torch.no_grad():
            model.encode(history)
            model.encode(changed)
            model.encode(included)
    finally:
        handle.remove()
    torch.testing.assert_close(snapshots[0][:, 0], snapshots[1][:, 0], rtol=0, atol=0)
    assert not torch.equal(snapshots[0][:, 0], snapshots[2][:, 0])


@pytest.mark.parametrize("model_type", [CompanyModel, CompanyModelV31], ids=["v3", "v3_1"])
def test_peer_summary_is_zero_without_other_issuers(inputs, model_type):
    stats, history, _ = inputs
    history["issuer_group"] = torch.zeros(2, 8, dtype=torch.long)
    model = model_type(stats, peers=True).eval()
    snapshots = []
    handle = model.peer_map.register_forward_pre_hook(
        lambda _module, args: snapshots.append(args[0].detach().clone())
    )
    try:
        with torch.no_grad():
            model.encode(history)
    finally:
        handle.remove()
    torch.testing.assert_close(snapshots[0], torch.zeros_like(snapshots[0]), rtol=0, atol=0)


def test_signed_growth_and_partial_debt_are_not_false_observations():
    assert signed_change(-1, -2) == 0.5
    clock = SessionClock()
    rows = []
    for tag, value in [
        ("Assets", 100),
        ("CashAndCashEquivalentsAtCarryingValue", 20),
        ("LongTermDebtCurrent", 10),
    ]:
        rows.append(
            {
                "cik": "0000000001",
                "accession": "a",
                "concept": tag,
                "unit": "USD",
                "value": value,
                "filed_at": "2015-02-13",
                "period_start": None,
                "period_end": "2014-12-31",
                "form": "10-K",
                "fiscal_period": "FY",
            }
        )
    events = accession_events(pd.DataFrame(rows), clock)
    assert events[0]["values"]["cash_assets"] == 0.2
    assert "complete_debt_assets" not in events[0]["values"]
    assert events[0]["available_at"] > pd.Timestamp(clock.issue("2015-02-13")).value


def test_all_objective_arms_register_identical_modules(inputs):
    stats, _, _ = inputs
    schemas = []
    for arm in ("D", "K", "FIXED", "EMA", "MULTI"):
        schemas.append(
            [(k, tuple(v.shape)) for k, v in CompanyModel(stats, arm).state_dict().items()]
        )
    assert all(s == schemas[0] for s in schemas)


def test_partial_eigenvalue_tie_has_rotation_invariant_queries():
    eigen = torch.tensor([[1.0, 1.0, 4.0]])
    a = torch.eye(3)[None]
    angle = torch.tensor(0.74)
    b = a.clone()
    b[0, :2, :2] = torch.stack(
        [torch.stack([angle.cos(), -angle.sin()]), torch.stack([angle.sin(), angle.cos()])]
    )
    torch.testing.assert_close(
        canonical_directions(eigen, a), canonical_directions(eigen, b), atol=1e-6, rtol=0
    )


def test_crps_numpy_and_tensor_and_equal_horizon_weighting():
    from worldline_models.company_response_v3.evaluation import crps, date_scores

    g = np.random.default_rng(4)
    draws = g.normal(size=(7, 5, 3))
    truth = g.normal(size=(5, 3))
    expected = fair_crps(torch.tensor(draws.transpose(1, 2, 0)), torch.tensor(truth)).numpy()
    np.testing.assert_allclose(crps(draws, truth), expected, atol=1e-12)
    values = np.zeros((1, 2, 3, 3, 1))
    values[..., 0, 0], values[..., 1, 0], values[..., 2, 0] = 1, 2, 3
    valid = np.ones((1, 2, 3, 3), bool)
    valid[:, :, 1:, 2] = False
    np.testing.assert_allclose(date_scores(values, valid, np.ones(3, bool)), [2.0])


def test_bootstrap_does_not_bridge_missing_calendar_dates():
    from worldline_models.company_response_v3.evaluation import paired_blocks

    result = paired_blocks(np.arange(8.0), [10, 11, 12, 13, 20, 21, 22, 23], block=3, count=100)
    assert result["segments"] == [4, 4]
    assert result["descriptive_only"]


def test_persistence_and_declustering_are_sequential():
    from worldline_models.company_response_v3.detector import episodes, physical_change

    signals = np.ones(125, bool)
    assert episodes(signals, signals) == [4, 64, 124]
    delta = np.broadcast_to(np.array([0.5, -0.1, 0.2]), (4, 3)).copy()
    a = {"beta": np.zeros((4, 3)), "scale": np.ones(4)}
    b = {"beta": delta, "scale": np.array([2, 1, 1, 1])}
    changed = physical_change(a, b)
    np.testing.assert_allclose(changed["specific"], [0, 0, 0], atol=1e-15)
    np.testing.assert_allclose(changed["common"], [0.5, -0.1, 0.2], atol=1e-15)
    assert changed["log_scale_change"] == np.log(2)


def test_heldout_issuer_values_cannot_change_training_gradients(inputs):
    from worldline_models.company_response_v3.objectives import paired_objective

    stats, history, labels = inputs
    history["fit_assets"][:, -1] = False
    labels["horizon_valid"][:, -1] = False
    labels["daily_valid"][:, -1] = False
    factors = torch.randn(2, 4, 21, 3) * 0.01
    residual = torch.randn(2, 4, 8, 21)
    queries = np.zeros((1, 8))
    queries[0, :2] = [0.5, -0.5]
    torch.manual_seed(33)
    first = CompanyModel(stats, "EMA")
    second = copy.deepcopy(first)
    changed_history, changed_labels = copy.deepcopy(history), copy.deepcopy(labels)
    changed_history["stock"][:, -1] = 1e4
    changed_history["facts"][:, -1] = 1e4
    changed_labels["daily"][:, -1] = 100
    changed_labels["returns"][:, -1] = 1e4
    for model, h, y in ((first, history, labels), (second, changed_history, changed_labels)):
        loss, _ = paired_objective(
            model, [h, h], y, [(factors, residual)] * 2, torch.ones(8, 3), queries, 0.1
        )
        loss.backward()
    for a, b in zip(first.history_parameters(), second.history_parameters(), strict=True):
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
