from __future__ import annotations

import torch

from worldline_models.dynamics import DualTimescaleLatentPredictor
from worldline_models.graph import DynamicGraphEncoder, RelationEdges
from worldline_models.masking import ObjectMaskFactory
from worldline_models.mismatch import ResidualCalibrator, ewma_persistence, one_sided_cusum
from worldline_models.models import ContextJEPA, StockJEPA
from worldline_models.relations import (
    learned_similarity_relation,
    sector_relation,
    trailing_correlation_relations,
)
from worldline_models.target import MomentumTargetEncoder
from worldline_models.world_model import ExpectedObservedWorldModel


def _cycle_edges(nodes: int) -> RelationEdges:
    source = torch.arange(nodes, dtype=torch.long)
    destination = source.roll(-1)
    return RelationEdges(torch.stack([source, destination]), torch.ones(nodes))


def test_typed_graph_is_width_safe_and_respects_source_mask() -> None:
    states = torch.randn(2, 5, 16, requires_grad=True)
    relation = _cycle_edges(5)
    source_mask = torch.ones(2, 5, dtype=torch.bool)
    source_mask[:, 0] = False
    model = DynamicGraphEncoder(
        16,
        ("sector", "correlation_positive"),
        heads=4,
        layers=2,
        dropout=0.0,
    )

    output = model(
        states,
        {"sector": relation},
        source_mask=source_mask,
    )
    output.latent.square().mean().backward()

    assert output.latent.shape == states.shape
    assert output.edge_attention["sector"].shape == (2, 5, 4)
    assert output.edge_attention["sector"][:, 0].eq(0).all()
    torch.testing.assert_close(output.relation_gates.sum(), torch.tensor(1.0))
    assert states.grad is not None


def test_dual_timescale_predictor_is_distributional_and_availability_safe() -> None:
    states = torch.randn(2, 11, 4, 16, requires_grad=True)
    observed = torch.ones(2, 11, 4, dtype=torch.bool)
    observed[:, :, -1] = False
    model = DualTimescaleLatentPredictor(
        16,
        horizons=3,
        slow_stride=4,
        layers=1,
        dropout=0.0,
    )

    forecast = model(states, observed)
    target = torch.randn_like(forecast.mean)
    target_mask = torch.ones(2, 3, 4, dtype=torch.bool)
    target_mask[:, :, -1] = False
    loss = forecast.loss(target, target_mask)
    loss.backward()

    assert forecast.mean.shape == forecast.log_scale.shape == (2, 3, 4, 16)
    assert forecast.mean[:, :, -1].eq(0).all()
    assert torch.isfinite(loss)


def test_target_encoder_tracks_online_encoder_without_gradients(stock_ontology) -> None:
    stock = StockJEPA(
        stock_ontology,
        token_dim=16,
        latent_dim=16,
        heads=4,
        layers=1,
        projection_dim=16,
        num_slices=8,
    )
    target = MomentumTargetEncoder.from_stock_jepa(stock, ema_decay=0.5)
    values = torch.randn(2, 3, 4, stock_ontology.feature_count)
    missing = torch.zeros_like(values, dtype=torch.bool)

    latent = target(values, missing)

    assert latent.shape == (2, 3, 4, 16)
    assert not latent.requires_grad
    assert all(not parameter.requires_grad for parameter in target.parameters())


def test_residual_calibration_persistence_and_change_point() -> None:
    generator = torch.Generator().manual_seed(12)
    reference = torch.randn(400, 8, generator=generator)
    calibrator = ResidualCalibrator(shrinkage=0.2).fit(reference)
    ordinary = calibrator.score(torch.zeros(1, 8))
    outlier = calibrator.score(torch.full((1, 8), 7.0))
    restored = ResidualCalibrator.from_state_dict(calibrator.state_dict())

    assert outlier.percentile.item() > ordinary.percentile.item()
    torch.testing.assert_close(
        restored.score(torch.full((1, 8), 7.0)).squared_mahalanobis,
        outlier.squared_mahalanobis,
    )
    scores = torch.tensor([[1.0], [3.0], [99.0], [3.0]])
    observed = torch.tensor([[True], [True], [False], [True]])
    persistent = ewma_persistence(scores, observed, half_life=2.0)
    assert persistent[2, 0] == persistent[1, 0]
    cusum = one_sided_cusum(torch.tensor([[0.0], [2.0], [2.0]]), drift=0.5)
    assert cusum[-1, 0] > cusum[1, 0]


def test_object_masking_preserves_at_least_one_peer() -> None:
    available = torch.tensor([[True, True, True, True], [False, True, True, False]])
    mask = ObjectMaskFactory(minimum_fraction=0.30, maximum_fraction=0.50, seed=2).make(available)

    assert (mask & ~available).sum() == 0
    assert (available & ~mask).sum(dim=1).ge(1).all()
    assert mask.sum(dim=1).ge(1).all()


def test_point_in_time_relation_builders_emit_non_negative_typed_edges() -> None:
    generator = torch.Generator().manual_seed(9)
    common = torch.randn(70, 1, generator=generator)
    first = common + 0.05 * torch.randn(70, 1, generator=generator)
    second = -common + 0.05 * torch.randn(70, 1, generator=generator)
    noise = torch.randn(70, 2, generator=generator)
    returns = torch.cat([common, first, second, noise], dim=1)
    relations = trailing_correlation_relations(
        returns,
        torch.ones_like(returns, dtype=torch.bool),
        topk=2,
        minimum_history=40,
        minimum_absolute_correlation=0.2,
    )
    sectors = sector_relation(torch.tensor([0, 0, 1, 1, 1]))
    learned = learned_similarity_relation(torch.randn(5, 8, generator=generator), topk=2)

    assert relations["correlation_positive"].edge_weight.ge(0).all()
    assert relations["correlation_negative"].edge_weight.ge(0).all()
    assert relations["correlation_positive"].edge_index.shape[0] == 2
    assert sectors.edge_index.shape[1] == 8
    assert learned.edge_index.shape[1] == 10


def test_expected_observed_modules_connect_end_to_end(stock_ontology, context_ontology) -> None:
    latent = 16
    stock = StockJEPA(
        stock_ontology,
        token_dim=16,
        latent_dim=latent,
        heads=4,
        layers=1,
        projection_dim=16,
        num_slices=8,
    )
    context = ContextJEPA(
        context_ontology,
        token_dim=16,
        latent_dim=latent,
        heads=4,
        layers=1,
        projection_dim=16,
        num_slices=8,
    )
    graph = DynamicGraphEncoder(latent, ("sector",), heads=4, layers=1, dropout=0.0)
    dynamics = DualTimescaleLatentPredictor(
        latent,
        horizons=2,
        slow_stride=2,
        layers=1,
        dropout=0.0,
    )
    model = ExpectedObservedWorldModel(stock, context, graph, dynamics)
    batch, time, nodes, horizon = 2, 4, 3, 2
    stock_values = torch.randn(batch, time, nodes, stock_ontology.feature_count)
    context_values = torch.randn(batch, time, context_ontology.feature_count)
    post_values = torch.randn(batch, horizon, nodes, stock_ontology.feature_count)
    relations = [{"sector": _cycle_edges(nodes)} for _ in range(time)]
    object_mask = torch.zeros(batch, nodes, dtype=torch.bool)
    object_mask[:, 0] = True

    output = model(
        stock_values,
        torch.zeros_like(stock_values, dtype=torch.bool),
        context_values,
        torch.zeros_like(context_values, dtype=torch.bool),
        torch.randn(batch, context_ontology.feature_count),
        torch.zeros(batch, context_ontology.feature_count, dtype=torch.bool),
        relations,
        post_values,
        torch.zeros_like(post_values, dtype=torch.bool),
        pre_node_observed=torch.ones(batch, time, nodes, dtype=torch.bool),
        post_node_observed=torch.ones(batch, horizon, nodes, dtype=torch.bool),
        object_mask=object_mask,
    )
    output.prediction_loss.backward()

    assert output.forecast.mean.shape == output.observed_latent.shape
    assert output.residual.shape == (batch, horizon, nodes, latent)
    assert output.graph_latent.shape == (batch, time, nodes, latent)
    assert torch.isfinite(output.prediction_loss)
