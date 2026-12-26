from __future__ import annotations

from pathlib import Path

import pytest

from worldline_models.data import FeatureDataset, FeatureStore

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STORE_ROOT = PROJECT_ROOT / "data/processed/feature_store/worldline_layer2_v1_2026-08-27"


def test_frozen_store_registry_and_context_shapes() -> None:
    store = FeatureStore.open(STORE_ROOT)
    context = FeatureDataset(
        store,
        "context",
        split="train",
        start="2010-01-01",
        end="2010-01-29",
    )

    assert store.dataset_version == "worldline_layer2_v1_2026-08-27"
    assert store.ontology("stock").feature_count == 56
    assert context.values.shape[1] == 131
    assert context.values.shape == context.missing.shape


def test_test_split_requires_explicit_unlock() -> None:
    store = FeatureStore.open(STORE_ROOT)
    with pytest.raises(PermissionError, match="final test split is locked"):
        FeatureDataset(store, "context", split="test")
