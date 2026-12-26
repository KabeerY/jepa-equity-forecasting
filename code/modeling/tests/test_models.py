from __future__ import annotations

import torch

from worldline_models.masking import FinanceMasker
from worldline_models.models import ContextJEPA, StockJEPA, _masked_content_token_loss


def test_stock_jepa_has_signed_64d_operational_latent(stock_ontology) -> None:
    values = torch.randn(12, stock_ontology.feature_count)
    missing = torch.zeros_like(values, dtype=torch.bool)
    masker = FinanceMasker(stock_ontology, seed=3)
    first = masker.make(values, missing)
    second = masker.make(values, missing)
    model = StockJEPA(
        stock_ontology,
        token_dim=32,
        latent_dim=64,
        heads=4,
        layers=1,
        projection_dim=32,
        num_slices=8,
    )

    output = model(values, missing, first.artificial_mask, second.artificial_mask)
    output["loss"].backward()

    assert output["latent"].shape == (12, 64)
    assert torch.isfinite(output["loss"])
    assert model.online_encoder.latent_head.weight.grad is not None


def test_context_film_starts_as_identity(context_ontology) -> None:
    values = torch.randn(10, context_ontology.feature_count)
    missing = torch.zeros_like(values, dtype=torch.bool)
    model = ContextJEPA(
        context_ontology,
        token_dim=32,
        latent_dim=64,
        heads=4,
        layers=1,
        projection_dim=32,
        num_slices=8,
    )
    latent, gamma, beta = model.encode(values, missing)

    assert latent.shape == gamma.shape == beta.shape == (10, 64)
    torch.testing.assert_close(gamma, torch.ones_like(gamma))
    torch.testing.assert_close(beta, torch.zeros_like(beta))


def test_ema_target_moves_toward_online_encoder(stock_ontology) -> None:
    model = StockJEPA(stock_ontology, token_dim=16, heads=4, layers=1, ema_decay=0.5)
    target = next(model.target_encoder.parameters())
    online = next(model.online_encoder.parameters())
    before = target.detach().clone()
    with torch.no_grad():
        online.add_(1.0)
    model.update_target()

    torch.testing.assert_close(target, before + 0.5)


def test_reg_token_baseline_has_no_foreign_distribution_objective(stock_ontology) -> None:
    values = torch.randn(8, stock_ontology.feature_count)
    missing = torch.zeros_like(values, dtype=torch.bool)
    masker = FinanceMasker(stock_ontology, seed=8)
    first = masker.make(values, missing)
    second = masker.make(values, missing)
    model = StockJEPA(
        stock_ontology,
        token_dim=16,
        heads=4,
        layers=1,
        regularizer="reg_token",
    )

    output = model(values, missing, first.artificial_mask, second.artificial_mask)

    assert output["view_loss"] == 0
    assert output["regularizer_loss"] == 0


def test_stock_geometry_loss_stays_fp32_under_autocast(stock_ontology) -> None:
    values = torch.randn(16, stock_ontology.feature_count)
    missing = torch.zeros_like(values, dtype=torch.bool)
    masker = FinanceMasker(stock_ontology, seed=13)
    first = masker.make(values, missing)
    second = masker.make(values, missing)
    model = StockJEPA(
        stock_ontology,
        token_dim=16,
        heads=4,
        layers=1,
        projection_dim=16,
        num_slices=8,
        regularizer="sigreg",
    )

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        output = model(values, missing, first.artificial_mask, second.artificial_mask)
    output["loss"].backward()

    assert output["loss"].dtype == torch.float32
    assert output["regularizer_loss"].dtype == torch.float32
    assert torch.isfinite(output["loss"])
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    )


def test_value_anchored_stock_objective_regularizes_operational_residual(stock_ontology) -> None:
    values = torch.randn(16, stock_ontology.feature_count)
    missing = torch.zeros_like(values, dtype=torch.bool)
    masker = FinanceMasker(stock_ontology, seed=21)
    first = masker.make(values, missing)
    second = masker.make(values, missing)
    group_ids = torch.arange(4).repeat_interleave(4)
    model = StockJEPA(
        stock_ontology,
        token_dim=16,
        latent_dim=16,
        heads=4,
        layers=1,
        objective="value_anchored_v2",
        regularizer="residual_redundancy",
        value_target="cross_sectional_residual",
    )
    model.eval()

    output = model(
        values,
        missing,
        first.artificial_mask,
        second.artificial_mask,
        group_ids=group_ids,
    )
    output["loss"].backward()

    assert output["value_loss"] > 0
    assert output["variance_loss"] >= 0
    assert output["covariance_loss"] >= 0
    assert model.value_predictor is not None
    assert model.value_predictor.weight.grad is not None
    assert model.online_encoder.latent_head.weight.grad is not None
    torch.testing.assert_close(output["latent"], model.encode(values, missing))


def test_content_token_loss_rejects_static_feature_identity_shortcut() -> None:
    samples, features, dimensions = 8, 3, 5
    static_identity = torch.randn(1, features, dimensions)
    sample_state = torch.linspace(-1.0, 1.0, samples)[:, None, None]
    target = static_identity + sample_state
    predicted = static_identity.expand(samples, -1, -1).clone().requires_grad_(True)
    mask = torch.ones((samples, features), dtype=torch.bool)
    observed = torch.ones_like(mask)

    loss = _masked_content_token_loss(predicted, target, mask, observed)
    loss.backward()

    assert loss > 0
    assert predicted.grad is not None
