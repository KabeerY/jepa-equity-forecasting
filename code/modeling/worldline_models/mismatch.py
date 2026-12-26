from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(slots=True)
class CalibratedMismatch:
    squared_mahalanobis: torch.Tensor
    percentile: torch.Tensor
    upper_tail_probability: torch.Tensor


class ResidualCalibrator:
    """Module 6 shrinkage-Mahalanobis calibration fitted only on prior residuals."""

    def __init__(self, *, shrinkage: float = 0.10, jitter: float = 1e-5) -> None:
        if not 0.0 <= shrinkage <= 1.0:
            raise ValueError("shrinkage must be in [0, 1]")
        if jitter <= 0:
            raise ValueError("jitter must be positive")
        self.shrinkage = shrinkage
        self.jitter = jitter
        self.center: torch.Tensor | None = None
        self.cholesky: torch.Tensor | None = None
        self.reference_scores: torch.Tensor | None = None

    def fit(
        self,
        residuals: torch.Tensor,
        observed: torch.Tensor | None = None,
    ) -> ResidualCalibrator:
        if residuals.ndim < 2:
            raise ValueError("residuals must end in a latent dimension")
        latent = residuals.shape[-1]
        flat = residuals.detach().reshape(-1, latent).double().cpu()
        valid = torch.isfinite(flat).all(dim=1)
        if observed is not None:
            if observed.shape != residuals.shape[:-1]:
                raise ValueError("observed mask must match residual dimensions before latent")
            valid &= observed.detach().reshape(-1).bool().cpu()
        flat = flat[valid]
        if len(flat) <= latent:
            raise ValueError("calibration requires more residual rows than latent dimensions")
        center = flat.mean(dim=0)
        centered = flat - center
        covariance = centered.T @ centered / (len(centered) - 1)
        diagonal = torch.diag(torch.diag(covariance))
        covariance = (1.0 - self.shrinkage) * covariance + self.shrinkage * diagonal
        identity = torch.eye(latent, dtype=covariance.dtype)
        scale = covariance.diag().mean().clamp_min(1e-12)
        jitter = self.jitter * scale
        cholesky: torch.Tensor | None = None
        for _ in range(7):
            candidate, info = torch.linalg.cholesky_ex(covariance + jitter * identity)
            if int(info.max()) == 0:
                cholesky = candidate
                break
            jitter *= 10.0
        if cholesky is None:
            raise torch.linalg.LinAlgError("residual covariance stayed singular after jitter")
        self.center = center
        self.cholesky = cholesky
        self.reference_scores = torch.sort(self._distance(flat)).values
        return self

    def _require_fit(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.center is None or self.cholesky is None or self.reference_scores is None:
            raise RuntimeError("fit the residual calibrator before scoring")
        return self.center, self.cholesky, self.reference_scores

    def _distance(self, flat: torch.Tensor) -> torch.Tensor:
        center, cholesky, _ = self._require_fit_without_scores()
        centered = flat.double().cpu() - center
        whitened = torch.linalg.solve_triangular(cholesky, centered.T, upper=False).T
        return whitened.square().sum(dim=-1)

    def _require_fit_without_scores(self) -> tuple[torch.Tensor, torch.Tensor, None]:
        if self.center is None or self.cholesky is None:
            raise RuntimeError("fit the residual calibrator before scoring")
        return self.center, self.cholesky, None

    def score(self, residuals: torch.Tensor) -> CalibratedMismatch:
        _, _, reference = self._require_fit()
        shape = residuals.shape[:-1]
        distance = self._distance(residuals.detach().reshape(-1, residuals.shape[-1]))
        ranks = torch.searchsorted(reference, distance, right=True)
        percentile = ranks.double() / len(reference)
        upper_tail = (len(reference) - ranks + 1).double() / (len(reference) + 1)
        device = residuals.device
        dtype = residuals.dtype
        return CalibratedMismatch(
            squared_mahalanobis=distance.reshape(shape).to(device=device, dtype=dtype),
            percentile=percentile.reshape(shape).to(device=device, dtype=dtype),
            upper_tail_probability=upper_tail.reshape(shape).to(device=device, dtype=dtype),
        )

    def state_dict(self) -> dict[str, object]:
        center, cholesky, reference = self._require_fit()
        return {
            "format_version": 1,
            "shrinkage": self.shrinkage,
            "jitter": self.jitter,
            "center": center,
            "cholesky": cholesky,
            "reference_scores": reference,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> ResidualCalibrator:
        calibrator = cls(
            shrinkage=float(state["shrinkage"]),
            jitter=float(state["jitter"]),
        )
        calibrator.center = torch.as_tensor(state["center"]).double().cpu()
        calibrator.cholesky = torch.as_tensor(state["cholesky"]).double().cpu()
        calibrator.reference_scores = torch.as_tensor(state["reference_scores"]).double().cpu()
        return calibrator


def ewma_persistence(
    scores: torch.Tensor,
    observed: torch.Tensor,
    *,
    half_life: float = 20.0,
) -> torch.Tensor:
    """Availability-aware persistence; missing dates carry state rather than becoming zero."""

    if scores.ndim != 2 or observed.shape != scores.shape:
        raise ValueError("scores and observed must have shape [time, nodes]")
    if half_life <= 0:
        raise ValueError("half_life must be positive")
    decay = math.exp(math.log(0.5) / half_life)
    state = torch.zeros(scores.shape[1], dtype=scores.dtype, device=scores.device)
    initialized = torch.zeros(scores.shape[1], dtype=torch.bool, device=scores.device)
    result = torch.full_like(scores, torch.nan)
    for time_index in range(scores.shape[0]):
        valid = observed[time_index].bool() & torch.isfinite(scores[time_index])
        first = valid & ~initialized
        continuing = valid & initialized
        state[first] = scores[time_index, first]
        state[continuing] = (
            decay * state[continuing] + (1.0 - decay) * scores[time_index, continuing]
        )
        initialized |= valid
        result[time_index, initialized] = state[initialized]
    return result


def one_sided_cusum(
    standardized_scores: torch.Tensor,
    *,
    drift: float = 0.5,
) -> torch.Tensor:
    """Simple change-point baseline retained beside the learned mismatch detector."""

    if standardized_scores.ndim != 2:
        raise ValueError("standardized_scores must have shape [time, nodes]")
    result = torch.zeros_like(standardized_scores)
    for time_index in range(standardized_scores.shape[0]):
        previous = result[time_index - 1] if time_index else 0.0
        current = torch.nan_to_num(standardized_scores[time_index], nan=0.0)
        result[time_index] = torch.clamp(previous + current - drift, min=0.0)
    return result
