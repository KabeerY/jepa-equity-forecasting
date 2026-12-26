from __future__ import annotations

import numpy as np
from scipy.stats import norm


def pinball(y: np.ndarray, quantiles: np.ndarray, levels: np.ndarray) -> np.ndarray:
    residual = y[:, :, None] - quantiles
    return np.maximum(levels * residual, (levels - 1) * residual)


def normal_crps(y: np.ndarray, mean: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    z = (y - mean) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def query_bank(n_assets: int, seed: int) -> tuple[list[str], np.ndarray]:
    if n_assets != 8:
        raise ValueError("The predeclared query bank requires the eight-ETF case study")
    rng = np.random.default_rng(seed)
    fixed = np.zeros((3, n_assets))
    fixed[0] = 1 / n_assets
    fixed[1, :3] = 1 / 3
    fixed[2, [3, 5, 6]] = 1 / 3
    baskets = np.concatenate([fixed, rng.dirichlet(np.ones(n_assets), size=16)])
    names = [f"basket_{i:02d}" for i in range(len(baskets))]
    spreads = []
    for i in range(n_assets):
        for j in range(i + 1, n_assets):
            weights = np.zeros(n_assets)
            weights[i], weights[j] = 0.5, -0.5
            spreads.append(weights)
            names.append(f"spread_{i}_{j}")
    return names, np.concatenate([baskets, spreads])


def query_distribution(
    mean: np.ndarray, sigma: np.ndarray, correlation: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    exposure = sigma[:, None, :] * weights[None, :, :]
    variance = np.einsum("nqi,ij,nqj->nq", exposure, correlation, exposure, optimize=True)
    return mean @ weights.T, np.sqrt(np.maximum(variance, 1e-16))


def paired_block_interval(
    difference: np.ndarray, origin_indices: np.ndarray, block: int, repetitions: int, seed: int
) -> dict:
    """Resample paired date-level losses in calendar-session blocks, including support gaps."""
    order = np.argsort(origin_indices)
    origin_indices, difference = origin_indices[order], difference[order]
    if len(np.unique(origin_indices)) != len(origin_indices) or not np.isfinite(difference).all():
        raise ValueError("Require one finite paired score per unique forecast origin")
    dense = np.full(origin_indices[-1] - origin_indices[0] + 1, np.nan)
    dense[origin_indices - origin_indices[0]] = difference
    block = min(block, len(dense))
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(repetitions):
        starts = rng.integers(0, len(dense) - block + 1, size=int(np.ceil(len(dense) / block)))
        indices = (starts[:, None] + np.arange(block)).ravel()[: len(dense)]
        sampled = dense[indices]
        if np.isfinite(sampled).any():
            means.append(np.nanmean(sampled))
    if not means:
        raise ValueError("No observed values in bootstrap samples")
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "mean_difference": float(difference.mean()),
        "low_95": float(low),
        "high_95": float(high),
        "block_sessions": block,
        "repetitions": len(means),
        "origins": len(difference),
        "interpretation": "nominal exploratory paired interval; no multiplicity adjustment",
    }
