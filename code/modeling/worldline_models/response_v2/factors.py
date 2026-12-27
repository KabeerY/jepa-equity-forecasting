"""Transparent causal factor block law; one common market path for every security."""

from __future__ import annotations

import numpy as np


class FactorBlockLaw:
    def __init__(self, factors: np.ndarray, session_ids: np.ndarray, horizon: int = 20):
        x = np.asarray(factors, dtype=np.float64)
        ids = np.asarray(session_ids, dtype=np.int64)
        if x.ndim != 2 or x.shape[1] != 3 or len(x) != len(ids):
            raise ValueError("Expected aligned three-factor history")
        if len(x) < horizon + 39 or not np.isfinite(x).all() or np.any(np.diff(ids) <= 0):
            raise ValueError("insufficient_finite_ordered_factor_history")
        gaps = np.flatnonzero(np.diff(ids) != 1)
        if len(gaps):
            x, ids = x[gaps[-1] + 1 :], ids[gaps[-1] + 1 :]
        if len(x) < horizon + 39:
            raise ValueError("insufficient_post_gap_factor_history")
        variance = np.full(3, 1e-4)
        innovations = []
        for row in x:
            innovations.append(row / np.sqrt(np.maximum(variance, 1e-10)))
            variance = 0.94 * variance + 0.06 * row**2
        z = np.asarray(innovations)[-252:]
        recent_ids = ids[-252:]
        blocks = [
            z[i : i + horizon]
            for i in range(len(z) - horizon + 1)
            if np.all(np.diff(recent_ids[i : i + horizon]) == 1)
        ]
        if len(blocks) < 40:
            raise ValueError("fewer_than_40_contiguous_factor_blocks")
        self.blocks = np.asarray(blocks)
        # Exact zero ensemble-law drift at each step; estimated from past blocks only.
        self.blocks -= self.blocks.mean(axis=0, keepdims=True)
        self.scale = np.sqrt(np.maximum(variance, 1e-10))
        self.horizon = horizon

    def sample(self, count: int, rng: np.random.Generator) -> np.ndarray:
        indexes = rng.integers(len(self.blocks), size=count)
        return self.blocks[indexes] * self.scale


def response_scenarios(
    factors: np.ndarray,
    intercept: np.ndarray,
    slopes: np.ndarray,
    scale: np.ndarray,
    correlation: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return [scenario,security,day] simple returns, including the capital floor."""
    s, h, _ = factors.shape
    n = len(intercept)
    correlation = np.asarray(correlation, dtype=float)
    if correlation.shape != (n, n) or not np.allclose(correlation, correlation.T):
        raise ValueError("Invalid residual correlation")
    if not np.allclose(np.diag(correlation), 1) or np.any(scale <= 0):
        raise ValueError("Invalid residual scale")
    chol = np.linalg.cholesky(correlation)
    gaussian = rng.standard_normal((s, h, n)) @ chol.T
    residual = gaussian * np.sqrt(5 / rng.chisquare(7, size=(s, h, 1)))
    mean = np.einsum("shf,nf->shn", factors, slopes) + intercept
    return np.maximum(-1, mean + scale * residual).transpose(0, 2, 1)


def terminal_returns(paths: np.ndarray) -> np.ndarray:
    if not np.isfinite(paths).all() or np.any(paths < -1):
        raise ValueError("Invalid simple-return paths")
    return np.cumprod(1 + paths, axis=-1) - 1
