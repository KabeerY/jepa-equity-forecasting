from __future__ import annotations

import torch

from worldline_models.regularizers import (
    RDMReg,
    RedundancyReductionReg,
    SIGReg,
    VICReg,
    VISReg,
)


def test_sigreg_prefers_gaussian_over_collapsed_samples() -> None:
    gaussian = torch.randn(1024, 16)
    collapsed = torch.zeros_like(gaussian)
    gaussian_loss = SIGReg(16, num_slices=64, seed=1)(gaussian)
    collapsed_loss = SIGReg(16, num_slices=64, seed=1)(collapsed)

    assert gaussian_loss < collapsed_loss


def test_rdmreg_is_differentiable_and_finite() -> None:
    first = torch.relu(torch.randn(128, 16, requires_grad=True))
    second = torch.relu(torch.randn(128, 16, requires_grad=True))
    loss = RDMReg(16, num_slices=32)(first, second)
    loss.backward()

    assert torch.isfinite(loss)
    assert first.grad_fn is not None


def test_vicreg_variance_term_pushes_back_on_collapsed_operational_latent() -> None:
    collapsed = torch.zeros(128, 16, requires_grad=True)
    spread = torch.randn(128, 16)
    regularizer = VICReg(16, variance_target=0.25)
    collapsed_variance, _ = regularizer(collapsed, collapsed)
    spread_variance, _ = regularizer(spread, spread)
    collapsed_variance.backward()

    assert collapsed_variance > spread_variance
    assert collapsed.grad is not None
    assert torch.isfinite(collapsed.grad).all()


def test_visreg_is_finite_and_differentiable() -> None:
    first = torch.randn(128, 16, requires_grad=True)
    second = torch.randn(128, 16, requires_grad=True)
    scale, shape, center = VISReg(16, num_slices=16)(first, second)
    loss = scale + 0.05 * shape + 0.01 * center
    loss.backward()

    assert torch.isfinite(loss)
    assert first.grad is not None
    assert torch.isfinite(first.grad).all()


def test_redundancy_reduction_penalizes_one_factor_replication() -> None:
    factor = torch.randn(512, 1)
    replicated = factor.repeat(1, 16)
    independent = torch.randn(512, 16)
    regularizer = RedundancyReductionReg(16)
    _, replicated_loss = regularizer(replicated, replicated)
    _, independent_loss = regularizer(independent, independent)

    assert replicated_loss > independent_loss
