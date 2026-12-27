import numpy as np
import pytest
import torch

from worldline_models.response_v2.factors import (
    FactorBlockLaw,
    response_scenarios,
    terminal_returns,
)
from worldline_models.response_v2.metrics import ensemble_crps
from worldline_models.response_v2.state import HistoryBatch, ResponseCore
from worldline_models.response_v2.targets import (
    AnchorBank,
    fit_anchor_bank,
    local_affine,
    neighborhood,
)
from worldline_models.response_v2.training import (
    fixture_batch,
    fixture_loss,
    load_checkpoint,
    save_checkpoint,
    torch_crps,
)


def test_anchor_teacher_density_bias_and_local_linear_control():
    bank = AnchorBank(
        np.array([0.0]), np.array([1.0]), np.array([[1.0], [-1.0]]), 1.0, "fixture", "fixture"
    )
    answers = []
    for scale in (1, 2):
        factors = np.repeat([-scale, scale], 10).astype(float)[:, None]
        stats = neighborhood(factors, bank)
        raw = stats["weights"] @ factors[:, 0]
        assert stats["supported"].all()
        np.testing.assert_allclose(raw, [scale * np.tanh(scale), -scale * np.tanh(scale)])
        fit = local_affine(factors, factors[:, 0], bank)
        np.testing.assert_allclose(fit["at_anchor"], [1, -1], atol=1e-12)
        np.testing.assert_allclose(raw - bank.anchors[:, 0], stats["centroid_offset"][:, 0])
        answers.append(raw[0])
    assert answers[1] > answers[0]  # Same true sensitivity; teacher still moves.


def test_local_linear_rank_abstention_and_missing_support():
    bank = AnchorBank(np.zeros(3), np.ones(3), np.zeros((1, 3)), 1.0, "fixture", "fixture")
    x = np.ones((20, 3)) * np.linspace(-0.1, 0.1, 20)[:, None]
    fit = local_affine(x, x[:, 0], bank)
    assert fit["rank"] == [2] and fit["supported"] == [False]
    stats = neighborhood(x, bank, np.zeros(20, dtype=bool))
    assert not stats["supported"].any() and not stats["weights"].any()


def test_frozen_bank_3d_affine_control():
    rng = np.random.default_rng(11)
    bank = fit_anchor_bank(rng.normal(size=(128, 3)), "2018-12-31")
    factors = rng.normal(size=(126, 3))
    beta = np.array([0.8, -0.4, 0.25])
    actual = factors @ beta + 0.2
    fixed_response = (bank.anchors * bank.scale + bank.center) @ beta + 0.2
    fit = local_affine(factors, actual, bank)
    supported = np.asarray(fit["supported"])
    assert supported.any()
    np.testing.assert_allclose(
        np.array(fit["at_anchor"], dtype=float)[supported], fixed_response[supported], atol=1e-12
    )
    assert not bank.anchors.flags.writeable


def test_factor_blocks_gap_and_shared_path():
    rng = np.random.default_rng(1)
    factors = rng.normal(0, 0.01, size=(252, 3))
    law = FactorBlockLaw(factors, np.arange(252))
    np.testing.assert_allclose(law.blocks.mean(0), 0, atol=1e-14)
    first = law.sample(100, np.random.default_rng(2))
    second = law.sample(100, np.random.default_rng(2))
    np.testing.assert_array_equal(first, second)
    # Older blocks may not bridge a reserved or missing calendar span.
    ids = np.arange(252)
    ids[-20:] += 400
    with pytest.raises(ValueError, match="post_gap"):
        FactorBlockLaw(factors, ids)
    paths = response_scenarios(
        first, np.zeros(2), np.ones((2, 3)), np.ones(2) * 1e-12, np.eye(2), np.random.default_rng(3)
    )
    np.testing.assert_allclose(paths[:, 0], paths[:, 1], atol=1e-10)
    np.testing.assert_array_equal(terminal_returns(np.array([[-1.0, 0.2, 4.0]])), [[-1, -1, -1]])


def make_model():
    torch.manual_seed(7)
    torch.set_num_threads(2)
    return ResponseCore(torch.randn(8, 3), 1.0)


def test_neural_mask_padding_permutation_and_teacher_gradients():
    model = make_model()
    batch, future_factors, future_returns = fixture_batch()
    first = model.parameters_at_issue(batch)
    order = torch.tensor([2, 0, 3, 1])
    shuffled = HistoryBatch(
        batch.values[:, order],
        batch.mask[:, order],
        batch.age[:, order],
        batch.context,
        batch.context_mask,
        batch.context_age,
        batch.present[:, order],
        batch.lead,
    )
    for original, permuted in zip(first, model.parameters_at_issue(shuffled), strict=True):
        torch.testing.assert_close(original[:, order], permuted)
    padded = HistoryBatch(
        torch.cat([batch.values, torch.randn_like(batch.values[:, :1]) * 100], 1),
        torch.cat([batch.mask, torch.zeros_like(batch.mask[:, :1])], 1),
        torch.cat([batch.age, torch.zeros_like(batch.age[:, :1])], 1),
        batch.context,
        batch.context_mask,
        batch.context_age,
        torch.cat([batch.present, torch.zeros_like(batch.present[:, :1])], 1),
        batch.lead,
    )
    for original, enlarged in zip(first, model.parameters_at_issue(padded), strict=True):
        torch.testing.assert_close(original, enlarged[:, :4])
    loss = model.embedding_loss(batch, future_factors, future_returns)
    loss.backward()
    assert all(p.grad is None for p in model.teacher.parameters())
    assert any(p.grad is not None for p in model.predictor.parameters())
    before = [p.clone() for p in model.teacher.parameters()]
    with torch.no_grad():
        for parameter in model.value_map.parameters():
            parameter.add_(1)
    model.update_teacher()
    for old, new in zip(before, model.teacher.parameters(), strict=True):
        torch.testing.assert_close(new, old + 0.01)


def test_forecast_does_not_use_future_teacher_labels():
    model = make_model()
    batch, future_factors, future_returns = fixture_batch()
    scenario_factors = torch.ones(2, 8, 20, 3)
    residual = torch.zeros(2, 8, 4, 20)
    first = model.draw(batch, scenario_factors, residual)
    model.embedding_loss(batch, future_factors * 100, future_returns * -100)
    second = model.draw(batch, scenario_factors, residual)
    torch.testing.assert_close(first, second, atol=0, rtol=0)


def test_heldout_issuer_cannot_change_fitted_peer_predictions():
    model = make_model()
    batch, _, _ = fixture_batch()
    batch.peer_eligible = torch.tensor([[True, True, False, False]]).expand(2, -1)
    first = model.parameters_at_issue(batch)
    batch.values = batch.values.clone()
    batch.values[:, 2:] *= 100
    second = model.parameters_at_issue(batch)
    for original, changed in zip(first, second, strict=True):
        torch.testing.assert_close(original[:, :2], changed[:, :2], atol=0, rtol=0)


def test_torch_scoring_matches_independent_numpy():
    generator = np.random.default_rng(4)
    x = generator.normal(size=(3, 8))
    y = generator.normal(size=3)
    actual = torch_crps(torch.tensor(x), torch.tensor(y)).numpy()
    np.testing.assert_allclose(actual, ensemble_crps(x, y, fair=True), atol=1e-12)


def test_exact_cpu_resume_optimizer_teacher_and_rng(tmp_path):
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    data = fixture_batch()

    def step(m, o, index):
        o.zero_grad(set_to_none=True)
        loss, _ = fixture_loss(m, data, index)
        loss.backward()
        o.step()
        m.update_teacher()

    step(model, optimizer, 0)
    save_checkpoint(
        tmp_path / "last.pt", model, optimizer, 1, contract_hash="fixture_data_and_config"
    )
    step(model, optimizer, 1)
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    restored = make_model()
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="data/config"):
        load_checkpoint(tmp_path / "last.pt", restored, restored_optimizer, contract_hash="changed")
    cursor = load_checkpoint(
        tmp_path / "last.pt", restored, restored_optimizer, contract_hash="fixture_data_and_config"
    )
    assert cursor == 1
    step(restored, restored_optimizer, cursor)
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, expected[name], atol=0, rtol=0)
