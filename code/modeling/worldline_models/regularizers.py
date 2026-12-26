from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _off_diagonal(matrix: torch.Tensor) -> torch.Tensor:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("off-diagonal extraction expects a square matrix")
    size = matrix.shape[0]
    return matrix.flatten()[:-1].view(size - 1, size + 1)[:, 1:].flatten()


class VICReg(nn.Module):
    """Direct variance/covariance protection for the representation consumed downstream."""

    def __init__(
        self,
        latent_dim: int,
        *,
        variance_target: float = 0.25,
        covariance_weight: float = 0.05,
        epsilon: float = 1e-4,
    ) -> None:
        super().__init__()
        if variance_target <= 0:
            raise ValueError("variance_target must be positive")
        if covariance_weight < 0:
            raise ValueError("covariance_weight cannot be negative")
        self.latent_dim = latent_dim
        self.variance_target = variance_target
        self.covariance_weight = covariance_weight
        self.epsilon = epsilon

    def _one_view(self, embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if embeddings.ndim != 2 or embeddings.shape[1] != self.latent_dim:
            raise ValueError("VICReg expects [samples, latent_dim]")
        if len(embeddings) < 2:
            zero = embeddings.sum() * 0.0
            return zero, zero
        centered = embeddings - embeddings.mean(dim=0, keepdim=True)
        standard_deviation = torch.sqrt(centered.var(dim=0, unbiased=False) + self.epsilon)
        # The hinge keeps a non-vanishing corrective signal near collapse without
        # insisting that every financial state dimension have exactly one scale.
        variance_loss = F.relu(self.variance_target - standard_deviation).mean()
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        covariance_loss = _off_diagonal(covariance).square().sum() / self.latent_dim
        return variance_loss, covariance_loss

    def forward(
        self, first: torch.Tensor, second: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        first_variance, first_covariance = self._one_view(first)
        second_variance, second_covariance = self._one_view(second)
        variance_loss = 0.5 * (first_variance + second_variance)
        covariance_loss = 0.5 * (first_covariance + second_covariance)
        return variance_loss, covariance_loss


class RedundancyReductionReg(nn.Module):
    """Variance floor plus scale-invariant off-diagonal correlation control."""

    def __init__(
        self,
        latent_dim: int,
        *,
        variance_target: float = 0.25,
        redundancy_weight: float = 0.02,
        epsilon: float = 1e-4,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.variance_target = variance_target
        self.redundancy_weight = redundancy_weight
        self.epsilon = epsilon

    def _one_view(self, embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if embeddings.ndim != 2 or embeddings.shape[1] != self.latent_dim:
            raise ValueError("redundancy reduction expects [samples, latent_dim]")
        if len(embeddings) < 2:
            zero = embeddings.sum() * 0.0
            return zero, zero
        centered = embeddings - embeddings.mean(dim=0, keepdim=True)
        standard_deviation = torch.sqrt(centered.var(dim=0, unbiased=False) + self.epsilon)
        variance_loss = F.relu(self.variance_target - standard_deviation).mean()
        standardized = centered / standard_deviation.clamp_min(self.epsilon)
        correlation = standardized.T @ standardized / max(1, len(standardized) - 1)
        redundancy_loss = _off_diagonal(correlation).square().sum() / self.latent_dim
        return variance_loss, redundancy_loss

    def forward(
        self, first: torch.Tensor, second: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        first_variance, first_redundancy = self._one_view(first)
        second_variance, second_redundancy = self._one_view(second)
        return (
            0.5 * (first_variance + second_variance),
            0.5 * (first_redundancy + second_redundancy),
        )


class VISReg(nn.Module):
    """Variance/shape regularization following the decoupled VISReg objective.

    WORLDLINE applies this objective directly to the operational latent (or its
    same-date cross-sectional residual), not to an auxiliary projector.
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        num_slices: int = 128,
        variance_target: float = 0.25,
        shape_weight: float = 0.05,
        center_weight: float = 0.01,
        epsilon: float = 1e-4,
        seed: int = 53,
    ) -> None:
        super().__init__()
        if num_slices <= 0:
            raise ValueError("num_slices must be positive")
        if variance_target <= 0:
            raise ValueError("variance_target must be positive")
        self.latent_dim = latent_dim
        self.num_slices = num_slices
        self.variance_target = variance_target
        self.shape_weight = shape_weight
        self.center_weight = center_weight
        self.epsilon = epsilon
        self.seed = seed
        self.register_buffer("step", torch.zeros((), dtype=torch.long))

    def _normal_quantiles(self, samples: int, source: torch.Tensor) -> torch.Tensor:
        probabilities = (
            torch.arange(samples, device=source.device, dtype=source.dtype) + 0.5
        ) / samples
        return math.sqrt(2.0) * torch.erfinv(2.0 * probabilities - 1.0)

    def _one_view(
        self,
        embeddings: torch.Tensor,
        directions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if embeddings.ndim != 2 or embeddings.shape[1] != self.latent_dim:
            raise ValueError("VISReg expects [samples, latent_dim]")
        if len(embeddings) < 2:
            zero = embeddings.sum() * 0.0
            return zero, zero, zero
        mean = embeddings.mean(dim=0, keepdim=True)
        centered = embeddings - mean
        standard_deviation = torch.sqrt(centered.var(dim=0, unbiased=False) + self.epsilon)
        scale_loss = (self.variance_target - standard_deviation).square().mean()
        # Stop-gradient scale normalization keeps distribution-shape gradients
        # from competing with the explicit scale term.
        normalized = centered / standard_deviation.detach().clamp_min(self.epsilon)
        projected = normalized @ directions
        quantiles = self._normal_quantiles(len(embeddings), embeddings)[:, None]
        shape_loss = (projected.sort(dim=0).values - quantiles).square().mean()
        center_loss = mean.square().mean()
        return scale_loss, shape_loss, center_loss

    def forward(
        self, first: torch.Tensor, second: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        generator = torch.Generator(device=first.device)
        generator.manual_seed(self.seed + int(self.step.item()))
        directions = torch.randn(
            self.latent_dim,
            self.num_slices,
            generator=generator,
            device=first.device,
            dtype=first.dtype,
        )
        directions = directions / directions.norm(dim=0, keepdim=True).clamp_min(1e-8)
        first_scale, first_shape, first_center = self._one_view(first, directions)
        second_scale, second_shape, second_center = self._one_view(second, directions)
        self.step.add_(1)
        return (
            0.5 * (first_scale + second_scale),
            0.5 * (first_shape + second_shape),
            0.5 * (first_center + second_center),
        )


class SIGReg(nn.Module):
    """Sketched isotropic-Gaussian regularization using sliced Epps-Pulley tests."""

    def __init__(
        self,
        latent_dim: int,
        *,
        num_slices: int = 128,
        t_max: float = 3.0,
        num_points: int = 17,
        seed: int = 23,
    ) -> None:
        super().__init__()
        if num_points % 2 != 1:
            raise ValueError("num_points must be odd")
        self.latent_dim = latent_dim
        self.num_slices = num_slices
        self.seed = seed
        t = torch.linspace(0, t_max, num_points, dtype=torch.float32)
        dt = t_max / (num_points - 1)
        weights = torch.full((num_points,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        phi = torch.exp(-0.5 * t.square())
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)
        self.register_buffer("step", torch.zeros((), dtype=torch.long))

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        if embeddings.ndim != 2 or embeddings.shape[1] != self.latent_dim:
            raise ValueError("SIGReg expects [samples, latent_dim]")
        generator = torch.Generator(device=embeddings.device)
        generator.manual_seed(self.seed + int(self.step.item()))
        directions = torch.randn(
            self.latent_dim,
            self.num_slices,
            generator=generator,
            device=embeddings.device,
            dtype=embeddings.dtype,
        )
        directions = directions / directions.norm(dim=0, keepdim=True).clamp_min(1e-8)
        projected = embeddings @ directions
        argument = projected.unsqueeze(-1) * self.t.to(embeddings.dtype)
        cos_mean = torch.cos(argument).mean(dim=0)
        sin_mean = torch.sin(argument).mean(dim=0)
        error = (cos_mean - self.phi.to(embeddings.dtype)).square() + sin_mean.square()
        self.step.add_(1)
        return ((error @ self.weights.to(embeddings.dtype)) * embeddings.shape[0]).mean()


class RDMReg(nn.Module):
    """Sliced two-sample matching to a rectified generalized-Gaussian target."""

    def __init__(
        self,
        latent_dim: int,
        *,
        num_slices: int = 128,
        p: float = 1.0,
        location: float = 0.0,
        scale: float | None = None,
        seed: int = 31,
    ) -> None:
        super().__init__()
        if p not in {1.0, 2.0}:
            raise ValueError("portable WORLDLINE RDMReg currently supports p=1 or p=2")
        self.latent_dim = latent_dim
        self.num_slices = num_slices
        self.p = p
        self.location = location
        self.scale = scale if scale is not None else (1 / math.sqrt(2) if p == 1 else 1.0)
        self.seed = seed
        self.register_buffer("step", torch.zeros((), dtype=torch.long))

    def _target(
        self, shape: torch.Size, source: torch.Tensor, generator: torch.Generator
    ) -> torch.Tensor:
        if self.p == 2.0:
            raw = torch.randn(shape, generator=generator, device=source.device, dtype=source.dtype)
            raw = self.location + self.scale * raw
        else:
            uniform = torch.rand(
                shape, generator=generator, device=source.device, dtype=source.dtype
            ).clamp_(1e-6, 1 - 1e-6)
            raw = self.location - self.scale * torch.sign(uniform - 0.5) * torch.log1p(
                -2 * torch.abs(uniform - 0.5)
            )
        return torch.relu(raw)

    def _one_view(
        self,
        rectified: torch.Tensor,
        directions: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        target = self._target(rectified.shape, rectified, generator)
        projected_features = rectified @ directions
        projected_target = target @ directions
        return (
            (projected_features.sort(dim=0).values - projected_target.sort(dim=0).values)
            .square()
            .mean()
        )

    def forward(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        if first.shape != second.shape or first.ndim != 2 or first.shape[1] != self.latent_dim:
            raise ValueError("RDMReg expects two [samples, latent_dim] views")
        generator = torch.Generator(device=first.device)
        generator.manual_seed(self.seed + int(self.step.item()))
        directions = torch.randn(
            self.latent_dim,
            self.num_slices,
            generator=generator,
            device=first.device,
            dtype=first.dtype,
        ).T
        directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-8)
        directions = directions.T
        loss = 0.5 * (
            self._one_view(first, directions, generator)
            + self._one_view(second, directions, generator)
        )
        self.step.add_(1)
        return loss
