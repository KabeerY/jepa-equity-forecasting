"""Shared historical market blocks and canonical, unit-variance joint innovations."""

from __future__ import annotations

import numpy as np
import torch


def sample(
    data, origins, lead, count=32, seed=61113031, device="cpu", direct=False, mode="historical"
):
    factors, innovations = [], []
    correlation = np.asarray(data.stats["return_correlation" if direct else "residual_correlation"])
    chol = np.linalg.cholesky(correlation)
    for origin in origins:
        issue = int(origin) - lead
        past = data.market_history(issue)
        if len(past) < 21:
            raise ValueError("No complete admitted market blocks")
        factor_rng = np.random.default_rng([seed, issue, 0])
        residual_rng = np.random.default_rng([seed, issue, 1])
        start = factor_rng.integers(0, len(past) - 20, size=count)
        f = past[start[:, None] + np.arange(21)]
        if mode == "volatility_scaled":
            long_scale = np.maximum(np.std(past, axis=0), 1e-5)
            short_scale = np.maximum(np.std(past[-20:], axis=0), 1e-5)
            center = np.asarray(data.stats["factor_center"])
            f = center + (f - center) * (short_scale / long_scale).clip(0.25, 4)
        elif mode == "independent":
            f = f.copy()
            for j in range(1, 3):
                f[..., j] = f[factor_rng.permutation(count), :, j]
        elif mode != "historical":
            raise ValueError("Unknown scenario computation")
        normal = residual_rng.standard_normal((count, 21, len(data.asset_ids))) @ chol.T
        noise = normal * np.sqrt(5 / residual_rng.chisquare(7, size=(count, 21, 1)))
        factors.append(f)
        innovations.append(noise.transpose(0, 2, 1))
    return torch.tensor(np.asarray(factors), dtype=torch.float32, device=device), torch.tensor(
        np.asarray(innovations), dtype=torch.float32, device=device
    )
