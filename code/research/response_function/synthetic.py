"""Predetermined function families; unseen laws never enter coder selection."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr


TRAIN_FAMILIES = ("linear", "interaction", "saturating", "asymmetric")
UNSEEN_FAMILIES = ("sinusoidal", "localized")


def law(f, theta, family):
    value = np.einsum("nld,nd->nl", f, theta[:, :3])
    a, b, c = f.transpose(2, 0, 1)
    if family == "interaction":
        value += theta[:, 3, None] * a * b
    elif family == "saturating":
        value += theta[:, 3, None] * np.tanh(1.5 * a)
    elif family == "asymmetric":
        value += theta[:, 3, None] * np.maximum(b, 0) + 0.2 * a * np.tanh(c)
    elif family == "sinusoidal":
        value += theta[:, 3, None] * np.sin(1.7 * a + 0.8 * b)
    elif family == "localized":
        value += (
            1.5 * theta[:, 3, None] * np.exp(-((a - 0.5) ** 2 + (b + 0.5) ** 2) / 0.3)
        )
    activity = 0.25 * np.abs(a) + theta[:, 4, None] * b + theta[:, 5, None] * np.tanh(c)
    sigma = 0.35 + 0.08 * np.abs(b)
    return value, activity, sigma


def true_observable(f, theta, family):
    mean, activity, sigma = law(f, theta, family)
    z = -mean / sigma
    downside = (mean**2 + sigma**2) * ndtr(z) - mean * sigma * np.exp(
        -z * z / 2
    ) / np.sqrt(2 * np.pi)
    return np.stack(
        (mean, (mean**2 + sigma**2 - 1) / 2, (downside - 0.5) / 1.5, activity), -1
    )


def episodes(seed, count, length=60, family="interaction", world="base", queries=None):
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, 0.45, (count, 6))
    f = rng.normal(size=(count, length, 3))
    if world == "volatility_shift":
        f *= np.array([1.8, 1.4, 1.2])
    elif world == "correlation_shift":
        f[..., 1] = 0.8 * f[..., 0] + 0.6 * f[..., 1]
    elif world == "weak_excitation":
        f *= 0.04
    elif world == "out_of_support":
        f += np.array([4, 3, 0])
    elif world == "serial_dependence":
        for t in range(1, length):
            f[:, t] = 0.75 * f[:, t - 1] + np.sqrt(1 - 0.75**2) * f[:, t]
    mean, activity, sigma = law(f, theta, family)

    def truth_function(q):
        return true_observable(q, theta, family)

    if world == "within_packet_change":
        after = theta.copy()
        after[:, 1] += 0.8
        mean2, activity2, _ = law(f, after, family)
        mean[:, length // 2 :] = mean2[:, length // 2 :]
        activity[:, length // 2 :] = activity2[:, length // 2 :]

        def truth_function(q):
            return 0.5 * (
                true_observable(q, theta, family) + true_observable(q, after, family)
            )

    errors = rng.normal(size=(count, length))
    if world == "serial_dependence":
        for t in range(1, length):
            errors[:, t] = 0.6 * errors[:, t - 1] + 0.8 * errors[:, t]
    y = np.stack(
        (mean + sigma * errors, activity + rng.normal(0, 0.3, (count, length))), -1
    )
    mask = np.ones_like(y, bool)
    if world == "missing_activity":
        mask[..., 1] = rng.random((count, length)) > 0.5
    if world == "missing_returns":
        mask[..., 0] = rng.random((count, length)) > 0.4
    fquery = (
        f.copy()
        if queries is None
        else np.broadcast_to(queries, (count, *queries.shape)).copy()
    )
    return {
        "f": f.astype("float32"),
        "y": np.where(mask, y, 0).astype("float32"),
        "mask": mask,
        "truth": truth_function(fquery).astype("float32"),
        "queries": fquery.astype("float32"),
    }


def bank(seed, count):
    pieces = [
        episodes(seed + i, count // 4, family=family)
        for i, family in enumerate(TRAIN_FAMILIES)
    ]
    return {
        key: np.concatenate([p[key] for p in pieces])
        for key in ("f", "y", "mask", "truth")
    }
