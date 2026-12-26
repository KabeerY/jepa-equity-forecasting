"""Frozen training-prefix anchors and explicitly biased neighborhood estimators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from .schema import digest


@dataclass(frozen=True)
class AnchorBank:
    center: np.ndarray
    scale: np.ndarray
    anchors: np.ndarray
    bandwidth: float
    fit_through: str
    input_hash: str

    def standardized(self, factors: np.ndarray) -> np.ndarray:
        return (np.asarray(factors) - self.center) / self.scale


def fit_anchor_bank(
    factors: np.ndarray, fit_through: str, seed: int = 61111, n_anchor: int = 8
) -> AnchorBank:
    x = np.asarray(factors, dtype=np.float64)
    if x.ndim != 2 or len(x) < n_anchor or not np.isfinite(x).all():
        raise ValueError("Insufficient finite training-prefix factor days")
    center, scale = x.mean(axis=0), x.std(axis=0)
    if np.any(scale <= 1e-12):
        raise ValueError("Unexcited factor in reference bank")
    normalized = (x - center) / scale
    distances = cdist(normalized, normalized)
    medoids = [int(np.random.default_rng(seed).integers(len(x)))]
    while len(medoids) < n_anchor:
        next_index = int(distances[:, medoids].min(axis=1).argmax())
        if next_index in medoids:
            raise ValueError("Not enough distinct reference factors")
        medoids.append(next_index)
    for _ in range(100):
        assignment = distances[:, medoids].argmin(axis=1)
        updated = []
        for k, old in enumerate(medoids):
            members = np.flatnonzero(assignment == k)
            updated.append(
                old
                if not len(members)
                else int(members[distances[np.ix_(members, members)].sum(axis=1).argmin()])
            )
        if updated == medoids:
            break
        medoids = updated
    else:
        raise ValueError("Anchor medoids did not converge")
    nearest = distances[:, medoids].min(axis=1)
    positive = nearest[nearest > 0]
    bandwidth = max(0.25, float(np.median(positive))) if len(positive) else 0.25
    arrays = [center, scale, normalized[medoids]]
    for array in arrays:
        array.setflags(write=False)
    return AnchorBank(*arrays, bandwidth, fit_through, digest(x.tolist()))


def neighborhood(
    factors: np.ndarray, bank: AnchorBank, valid: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    x = bank.standardized(factors)
    admitted = np.isfinite(x).all(axis=-1)
    if valid is not None:
        admitted &= np.asarray(valid, dtype=bool)
    clean = np.where(admitted[:, None], x, 0)
    diff = clean[None, :, :] - bank.anchors[:, None, :]
    squared = np.sum(diff**2, axis=-1)
    logs = -squared / (2 * bank.bandwidth**2)
    logs[:, ~admitted] = -np.inf
    weights = np.zeros_like(logs)
    if admitted.any():
        weights = np.exp(logs - logs.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
    ess = np.divide(
        1.0,
        (weights**2).sum(axis=-1),
        out=np.zeros(len(weights)),
        where=(weights**2).sum(axis=-1) > 0,
    )
    nearest = np.sqrt(np.where(admitted[None, :], squared, np.inf).min(axis=-1))
    supported = (ess >= 4) & (nearest <= bank.bandwidth) & (admitted.sum() >= 12)
    return {
        "weights": weights,
        "ess": ess,
        "nearest": nearest,
        "supported": supported,
        "centroid_offset": np.einsum("kd,kdc->kc", weights, diff),
        "complete_pairs": np.asarray(int(admitted.sum())),
    }


def local_affine(
    factors: np.ndarray,
    responses: np.ndarray,
    bank: AnchorBank,
    valid: np.ndarray | None = None,
) -> dict:
    y = np.asarray(responses, dtype=np.float64)
    finite = np.isfinite(y)
    if valid is not None:
        finite &= valid
    stats = neighborhood(factors, bank, finite)
    x = bank.standardized(factors)
    estimates, ranks, conditions, supported = [], [], [], []
    for k, anchor in enumerate(bank.anchors):
        use = stats["weights"][k] > 0
        design = np.column_stack([np.ones(use.sum()), x[use] - anchor])
        roots = np.sqrt(stats["weights"][k, use])
        matrix = design * roots[:, None]
        coef, _, rank, singular = np.linalg.lstsq(matrix, y[use] * roots, rcond=None)
        condition = (
            float(singular[0] / singular[-1]) if len(singular) and singular[-1] > 0 else None
        )
        box = bool(
            use.any()
            and np.all(anchor >= x[use].min(axis=0))
            and np.all(anchor <= x[use].max(axis=0))
        )
        ok = bool(
            stats["supported"][k]
            and rank == design.shape[1]
            and condition is not None
            and condition < 1e5
            and box
        )
        estimates.append(float(coef[0]) if ok else None)
        ranks.append(int(rank))
        conditions.append(condition)
        supported.append(ok)
    return {
        "at_anchor": estimates,
        "rank": ranks,
        "condition": conditions,
        "supported": supported,
        "geometry_check": "coordinate_box_only_not_full_convex_hull",
    }
