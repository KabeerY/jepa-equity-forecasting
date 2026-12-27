from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


def latent_health(latents: torch.Tensor) -> dict[str, float]:
    if latents.ndim != 2 or len(latents) < 2:
        raise ValueError("latent health requires at least two [sample, dimension] embeddings")
    z = latents.detach().double().cpu()
    if not torch.isfinite(z).all():
        raise FloatingPointError("latent health received non-finite embeddings")
    centered = z - z.mean(dim=0, keepdim=True)
    variance = centered.var(dim=0, unbiased=False)
    covariance = centered.T @ centered / max(1, len(z) - 1)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
    probabilities = eigenvalues / eigenvalues.sum().clamp_min(1e-12)
    effective_rank = torch.exp(-(probabilities * probabilities.clamp_min(1e-12).log()).sum())
    std = variance.sqrt().clamp_min(1e-8)
    correlation = covariance / std[:, None] / std[None, :]
    off_diagonal = correlation - torch.diag(torch.diag(correlation))
    return {
        "mean_dimension_variance": float(variance.mean()),
        "minimum_dimension_variance": float(variance.min()),
        "effective_rank": float(effective_rank),
        "effective_rank_fraction": float(effective_rank / z.shape[1]),
        "mean_absolute_off_diagonal_correlation": float(off_diagonal.abs().mean()),
        "mean_l2_norm": float(z.norm(dim=1).mean()),
        "near_zero_fraction": float(z.abs().lt(1e-6).float().mean()),
    }


def cross_sectional_latent_health(
    latents: torch.Tensor,
    dates: np.ndarray,
) -> dict[str, float | int]:
    """Separate same-date entity information from the common date component."""

    if latents.ndim != 2 or len(latents) != len(dates):
        raise ValueError("cross-sectional health requires aligned latents and dates")
    z = latents.detach().double().cpu()
    date_days = np.asarray(dates).astype("datetime64[D]")
    _, inverse_numpy = np.unique(date_days, return_inverse=True)
    inverse = torch.from_numpy(inverse_numpy).long()
    group_count = int(inverse.max().item()) + 1 if len(inverse) else 0
    counts = torch.bincount(inverse, minlength=group_count).double()
    sums = z.new_zeros((group_count, z.shape[1]))
    sums.index_add_(0, inverse, z)
    means = sums / counts[:, None].clamp_min(1.0)
    residuals = z - means[inverse]
    valid = counts[inverse] > 1
    residuals = residuals[valid]
    if len(residuals) < 2:
        raise ValueError("cross-sectional health needs repeated stock rows per date")
    total_centered = z - z.mean(dim=0, keepdim=True)
    total_variance = total_centered.var(dim=0, unbiased=False).sum()
    within_variance = residuals.var(dim=0, unbiased=False).sum()
    residual_health = latent_health(residuals)
    date_mean_health = latent_health(means) if len(means) >= 2 else None
    result: dict[str, float | int] = {
        "dates": group_count,
        "mean_entities_per_date": float(counts.mean()),
        "minimum_entities_per_date": int(counts.min()),
        "total_variance": float(total_variance),
        "within_date_variance": float(within_variance),
        "within_date_variance_share": float(within_variance / total_variance.clamp_min(1e-12)),
        "residual_effective_rank": residual_health["effective_rank"],
        "residual_effective_rank_fraction": residual_health["effective_rank_fraction"],
        "residual_mean_absolute_off_diagonal_correlation": residual_health[
            "mean_absolute_off_diagonal_correlation"
        ],
    }
    if date_mean_health is not None:
        result["date_mean_effective_rank"] = date_mean_health["effective_rank"]
    return result


def chronological_ridge_probe(
    latents: np.ndarray,
    targets: np.ndarray,
    dates: np.ndarray,
    *,
    train_end: str,
) -> dict[str, float]:
    valid = np.isfinite(targets)
    boundary = np.datetime64(train_end)
    fit = valid & (dates <= boundary)
    score = valid & (dates > boundary)
    if fit.sum() < 100 or score.sum() < 30:
        return {"r2": math.nan, "fit_rows": int(fit.sum()), "score_rows": int(score.sum())}
    model = Ridge(alpha=1.0).fit(latents[fit], targets[fit])
    predictions = model.predict(latents[score])
    return {
        "r2": float(r2_score(targets[score], predictions)),
        "fit_rows": int(fit.sum()),
        "score_rows": int(score.sum()),
    }
