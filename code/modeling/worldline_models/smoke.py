from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from worldline_models.config import resolve_path
from worldline_models.data import FeatureStore
from worldline_models.dynamics import DualTimescaleLatentPredictor
from worldline_models.graph import DynamicGraphEncoder, RelationEdges
from worldline_models.masking import ObjectMaskFactory
from worldline_models.mismatch import ResidualCalibrator
from worldline_models.models import ContextJEPA, StockJEPA
from worldline_models.world_model import ExpectedObservedWorldModel


def smoke_downstream(config: dict[str, Any], *, project_root: str | Path) -> dict[str, Any]:
    """Run a differentiable synthetic contract test without claiming model performance."""

    root = Path(project_root).expanduser().resolve()
    store = FeatureStore.open(resolve_path(root, config["data"]["feature_store"]))
    stock_ontology = store.ontology("stock")
    context_ontology = store.ontology("context")
    latent = int(config["module3"]["latent_dim"])
    horizons = int(config["data"]["forecast_horizons"])
    stock = StockJEPA(
        stock_ontology,
        token_dim=32,
        latent_dim=latent,
        heads=4,
        layers=1,
        projection_dim=32,
        num_slices=8,
        regularizer="none",
    )
    context = ContextJEPA(
        context_ontology,
        token_dim=32,
        latent_dim=latent,
        heads=4,
        layers=1,
        projection_dim=32,
        num_slices=8,
        regularizer="none",
    )
    graph = DynamicGraphEncoder(
        latent,
        tuple(config["module3"]["relation_names"]),
        heads=int(config["module3"]["heads"]),
        layers=1,
        dropout=0.0,
    )
    dynamics = DualTimescaleLatentPredictor(
        latent,
        horizons=horizons,
        slow_stride=int(config["module4"]["slow_stride"]),
        layers=1,
        dropout=0.0,
    )
    model = ExpectedObservedWorldModel(
        stock,
        context,
        graph,
        dynamics,
        target_ema_decay=float(config["module5"]["ema_decay"]),
    )
    generator = torch.Generator().manual_seed(2701)
    batch, time, nodes = 2, 8, 7
    stock_values = torch.randn(
        batch,
        time,
        nodes,
        stock_ontology.feature_count,
        generator=generator,
    )
    context_values = torch.randn(
        batch,
        time,
        context_ontology.feature_count,
        generator=generator,
    )
    post_values = torch.randn(
        batch,
        horizons,
        nodes,
        stock_ontology.feature_count,
        generator=generator,
    )
    source = torch.arange(nodes, dtype=torch.long)
    destination = source.roll(-1)
    cycle = RelationEdges(torch.stack([source, destination]), torch.ones(nodes))
    reverse = RelationEdges(torch.stack([destination, source]), torch.ones(nodes))
    relations = [{"sector": cycle, "correlation_positive": reverse} for _ in range(time)]
    available = torch.ones(batch, nodes, dtype=torch.bool)
    object_mask = ObjectMaskFactory(
        minimum_fraction=float(config["module3"]["object_mask_minimum"]),
        maximum_fraction=float(config["module3"]["object_mask_maximum"]),
        seed=2701,
    ).make(available)
    output = model(
        stock_values,
        torch.zeros_like(stock_values, dtype=torch.bool),
        context_values,
        torch.zeros_like(context_values, dtype=torch.bool),
        torch.randn(batch, context_ontology.feature_count, generator=generator),
        torch.zeros(batch, context_ontology.feature_count, dtype=torch.bool),
        relations,
        post_values,
        torch.zeros_like(post_values, dtype=torch.bool),
        pre_node_observed=torch.ones(batch, time, nodes, dtype=torch.bool),
        post_node_observed=torch.ones(batch, horizons, nodes, dtype=torch.bool),
        object_mask=object_mask,
    )
    output.prediction_loss.backward()
    calibration_reference = torch.randn(256, latent, generator=generator)
    calibrator = ResidualCalibrator(
        shrinkage=float(config["module6"]["shrinkage"]),
        jitter=float(config["module6"]["jitter"]),
    ).fit(calibration_reference)
    calibrated = calibrator.score(output.residual.detach())
    return {
        "kind": "synthetic_contract_smoke_test",
        "scientific_result": False,
        "feature_store": store.fingerprint(),
        "object_mask_fraction": float(object_mask.float().mean()),
        "graph_shape": list(output.graph_latent.shape),
        "forecast_shape": list(output.forecast.mean.shape),
        "observed_shape": list(output.observed_latent.shape),
        "finite_loss": bool(torch.isfinite(output.prediction_loss)),
        "finite_mismatch": bool(torch.isfinite(calibrated.squared_mahalanobis).all()),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }
