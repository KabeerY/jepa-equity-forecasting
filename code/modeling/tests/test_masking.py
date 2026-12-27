from __future__ import annotations

import torch

from worldline_models.masking import FinanceMasker, TemporalMaskFactory


def test_natural_missing_values_never_become_training_targets(stock_ontology) -> None:
    values = torch.randn(16, stock_ontology.feature_count)
    missing = torch.zeros_like(values, dtype=torch.bool)
    missing[:, 0] = True
    masker = FinanceMasker(stock_ontology, seed=7)

    for recipe in masker.recipes:
        view = masker.make(values, missing, recipe=recipe)
        assert not (view.artificial_mask & missing).any()
        assert view.artificial_mask.any(dim=1).all()


def test_lineage_mask_hides_overlapping_horizons_together(stock_ontology) -> None:
    values = torch.randn(32, stock_ontology.feature_count)
    missing = torch.zeros_like(values, dtype=torch.bool)
    view = FinanceMasker(stock_ontology, seed=2).make(values, missing, recipe="lineage")

    assert torch.equal(view.artificial_mask[:, 0], view.artificial_mask[:, 1])


def test_temporal_masks_are_reserved_and_shape_safe() -> None:
    tail = TemporalMaskFactory.causal_tail((2, 20, 6), tail=5, device=torch.device("cpu"))
    block = TemporalMaskFactory.time_family_block(
        (2, 20, 6), (1, 3), start=4, length=7, device=torch.device("cpu")
    )

    assert tail[:, :15].sum() == 0
    assert tail[:, 15:].all()
    assert block[:, 4:11][:, :, [1, 3]].all()
    assert int(block.sum()) == 2 * 7 * 2
