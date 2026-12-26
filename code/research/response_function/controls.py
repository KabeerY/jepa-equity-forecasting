"""Equally observed conditional estimators; no hidden simulation parameters."""

from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeRegressor


def obs(y):
    r, v = y[..., 0], y[..., 1]
    return np.stack((r, (r * r - 1) / 2, (np.minimum(r, 0) ** 2 - 0.5) / 1.5, v), -1)


def obs_mask(mask):
    return np.stack((mask[..., 0], mask[..., 0], mask[..., 0], mask[..., 1]), -1)


def basis(f, kind="quadratic"):
    if kind == "quadratic":
        a, b, c = f.T
        return np.c_[np.ones(len(f)), f, f * f, a * b, a * c, b * c]
    rng = np.random.default_rng(151150)
    w = rng.normal(size=(3, 12))
    shift = rng.uniform(-np.pi, np.pi, 12)
    return np.c_[np.ones(len(f)), f, np.sqrt(2 / 12) * np.cos(f @ w + shift)]


def ridge(x, y, mask, penalty, prior=None):
    k, d = x.shape[1], y.shape[1]
    output = np.zeros((k, d))
    prior = np.zeros_like(output) if prior is None else prior
    for j in range(d):
        use = mask[:, j]
        xx, yy = x[use], y[use, j]
        output[:, j] = np.linalg.solve(
            xx.T @ xx + penalty * np.eye(k), xx.T @ yy + penalty * prior[:, j]
        )
    return output


def pooled(reference, kind="quadratic"):
    x = basis(reference["f"], kind)
    a = ridge(x, obs(reference["y"]), obs_mask(reference["mask"]), 0.1)
    return lambda q: basis(q, kind) @ a


def predict(f, y, mask, q, method, reference, penalty=1.0):
    target = obs(y)
    observed = obs_mask(mask)
    prior_fn = pooled(reference)
    prior_query, prior_sample = prior_fn(q), prior_fn(f)
    if method == "POOLED":
        return prior_query
    residual = target - prior_sample
    if method in ("QUADRATIC", "RANDOM16"):
        kind = "quadratic" if method == "QUADRATIC" else "random"
        x, query = basis(f, kind), basis(q, kind)
        return prior_query + query @ ridge(x, residual, observed, penalty)
    prediction = prior_query.copy()
    for j in range(4):
        use = observed[:, j]
        if use.sum() < 2:
            continue
        if method == "KERNEL":
            xx = f[use]
            kernel = np.exp(-np.sum((xx[:, None] - xx[None]) ** 2, -1) / 6)
            weights = np.linalg.solve(
                kernel + penalty * np.eye(len(xx)), residual[use, j]
            )
            query_kernel = np.exp(-np.sum((q[:, None] - xx[None]) ** 2, -1) / 6)
            prediction[:, j] += query_kernel @ weights
        elif method == "TREE":
            tree = DecisionTreeRegressor(
                max_depth=4, min_samples_leaf=4, random_state=151150
            )
            tree.fit(f[use], residual[use, j])
            prediction[:, j] += tree.predict(q)
        else:
            raise ValueError(method)
    return prediction
