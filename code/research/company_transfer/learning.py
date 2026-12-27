"""Deterministic training helpers and matched, fit-only linear readouts."""

from __future__ import annotations

import random

import numpy as np
import torch

from .common import CONFIG, RUN, read


def setup(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batches(ids, batch_size):
    ids = np.asarray(ids)
    return np.array_split(ids, max(1, int(np.ceil(len(ids) / batch_size))))


@torch.no_grad()
def encode(encoder, data, ids=None):
    encoder.eval()
    ids = np.arange(len(data)) if ids is None else np.asarray(ids)
    return np.concatenate([encoder(data.h(rows)).cpu().numpy() for rows in batches(ids, 128)])


def standardize_fit(x):
    center = np.mean(x, 0)
    scale = np.std(x, 0)
    scale = np.where(scale > 1e-6, scale, 1)
    return {"center": center, "scale": scale}


def transform(x, normal):
    return (x - np.asarray(normal["center"])) / np.asarray(normal["scale"])


def ridge(x, y, penalty, weights=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    normal = standardize_fit(x)
    x = np.c_[np.ones(len(x)), transform(x, normal)]
    if y.ndim == 1:
        y = y[:, None]
    weights = np.ones(len(x)) if weights is None else weights
    coef = []
    for j in range(y.shape[1]):
        valid = np.isfinite(y[:, j])
        a, b, w = x[valid], y[valid, j], weights[valid]
        if len(a) < 2:
            coef.append(np.zeros(x.shape[1]))
            continue
        regularization = np.eye(x.shape[1]) * penalty
        regularization[0, 0] = 0
        coef.append(np.linalg.solve(a.T @ (w[:, None] * a) + regularization, a.T @ (w * b)))
    return {"normal": normal, "coef": np.stack(coef, -1), "penalty": penalty}


def ridge_predict(fit, x):
    return np.c_[np.ones(len(x)), transform(x, fit["normal"])] @ fit["coef"]


def quarter_weights(quarters):
    _, inverse, count = np.unique(quarters, return_inverse=True, return_counts=True)
    return len(quarters) / (len(count) * count[inverse])


def load_encoder(arm, seed):
    from information_expansion.model import Encoder
    cfg = read(CONFIG)
    path = RUN / "pretrain" / (f"INITIAL_{seed}.pt" if arm == "RANDOM" else f"{arm}_{seed}/selected.pt")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    encoder = Encoder(cfg["width"])
    encoder.load_state_dict(checkpoint["encoder"])
    encoder.eval()
    return encoder, path


def assert_contract():
    from .common import PROJECT, sha
    frozen = read(RUN / "training_contract.json")
    for name, digest in frozen["files"].items():
        if sha(PROJECT / name) != digest:
            raise ValueError("Frozen training contract changed: " + name)
    return frozen
