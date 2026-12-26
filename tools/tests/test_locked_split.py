"""The historical held-out-split gate must work without private source assets."""
import pytest


def test_final_split_is_locked_before_any_store_access():
    pytest.importorskip("torch")
    from worldline_models.data import FeatureDataset

    # An object without store methods proves the refusal precedes file/metadata IO.
    with pytest.raises(PermissionError, match="final test split is locked"):
        FeatureDataset(object(), "context", split="test")
