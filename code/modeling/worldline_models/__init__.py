"""WORLDLINE's portable representation and latent-dynamics package."""

from worldline_models.dynamics import DualTimescaleLatentPredictor, LatentForecast
from worldline_models.graph import DynamicGraphEncoder, RelationEdges
from worldline_models.mismatch import ResidualCalibrator
from worldline_models.models import ContextJEPA, StockJEPA
from worldline_models.ontology import FeatureOntology
from worldline_models.target import MomentumTargetEncoder
from worldline_models.world_model import ExpectedObservedWorldModel

__all__ = [
    "ContextJEPA",
    "DualTimescaleLatentPredictor",
    "DynamicGraphEncoder",
    "ExpectedObservedWorldModel",
    "FeatureOntology",
    "LatentForecast",
    "MomentumTargetEncoder",
    "RelationEdges",
    "ResidualCalibrator",
    "StockJEPA",
]

__version__ = "0.1.0"
