"""Independent observations with shared functions; truth is evaluation-only."""

from __future__ import annotations

import numpy as np

from response_function_v2.synthetic import law, true_observable


def parameters(seed, count):
    return np.random.default_rng(seed).normal(0, 0.45, (count, 6))


def draw(seed, theta, length, family, world="base", queries=None, changed=False):
    rng = np.random.default_rng(seed)
    theta = theta.copy()
    if changed:
        theta[:, 1] += 0.8
    n = len(theta)
    f = rng.normal(size=(n, length, 3))
    if world == "volatility_shift":
        f *= np.array([1.8, 1.4, 1.2])
    elif world == "correlation_shift":
        f[..., 1] = 0.8 * f[..., 0] + 0.6 * f[..., 1]
    elif world == "weak_excitation":
        f *= 0.04
    elif world == "out_of_support":
        f += np.array([4, 3, 0])
    elif world == "serial_dependence":
        for j in range(1, length):
            f[:, j] = 0.75 * f[:, j - 1] + np.sqrt(1 - 0.75**2) * f[:, j]
    mean, activity, noise = law(f, theta, family)
    error = rng.normal(size=(n, length))
    ve = rng.normal(size=(n, length))
    if world == "serial_dependence":
        for j in range(1, length):
            error[:, j] = 0.6 * error[:, j - 1] + 0.8 * error[:, j]
            ve[:, j] = 0.4 * ve[:, j - 1] + np.sqrt(1 - 0.4**2) * ve[:, j]
    mean_support = true_observable(f, theta, family)
    q = f if queries is None else np.broadcast_to(queries, (n, *queries.shape))
    truth = true_observable(q, theta, family)
    if world == "within_packet_change":
        new = theta.copy()
        new[:, 1] += 0.8
        m2, a2, _ = law(f, new, family)
        mean[:, length // 2 :] = m2[:, length // 2 :]
        activity[:, length // 2 :] = a2[:, length // 2 :]
        mean_support[:, length // 2 :] = true_observable(f, new, family)[
            :, length // 2 :
        ]
        truth = 0.5 * (truth + true_observable(q, new, family))
    y = np.stack((mean + noise * error, activity + 0.3 * ve), -1)
    mask = np.ones_like(y, bool)
    if world == "missing_activity":
        mask[..., 1] = rng.random((n, length)) > 0.5
    elif world == "missing_returns":
        mask[..., 0] = rng.random((n, length)) > 0.4
    data = {"f": f, "y": np.where(mask, y, 0), "mask": mask}
    return data, {"query_mean": truth, "support_mean": mean_support}
