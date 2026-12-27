"""Fit-only closed-form head repair on frozen states and simple as-of summaries."""

from __future__ import annotations

import json

import numpy as np
import torch
from scipy.linalg import solve

from review_forecasts import HERE, PROJECT, RUN
from worldline_models.company_response_v3_1.campaign import SEEDS, load_model
from worldline_models.company_response_v3_1.data import CompanyData
from worldline_models.company_response_v3_1.objectives import tensor_batch
from worldline_models.company_response_v3_1.teacher import packet_targets


PENALTIES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def latest(raw, mask):
    length = raw.shape[-2]
    i = np.where(
        mask, np.arange(length).reshape((1,) * (raw.ndim - 2) + (length, 1)), -1
    ).max(-2)
    value = np.take_along_axis(raw, np.maximum(0, i)[..., None, :], axis=-2)[..., 0, :]
    return [np.where(i >= 0, value, 0), (i >= 0).astype(float)]


def summaries(h):
    s, m = h["stock"], h["stock_observed"]
    c, cm = h["market"], h["market_observed"]
    batch, names = s.shape[:2]

    def broadcast(v):
        return np.broadcast_to(v[:, None, :], (batch, names, v.shape[-1]))

    cols = [
        h["beta"],
        np.log(h["scale"])[..., None],
        h["counts"][..., None] / 252,
        h["facts"],
        h["facts_observed"],
        h["facts_age"] / 460,
        broadcast(h["lead"][:, None]),
    ]
    cols += latest(s, m)
    cols += [broadcast(v) for v in latest(c, cm)]
    for w in (5, 20, 60):
        for raw, mask, shared in (
            (s[..., :1], m[..., :1], False),
            (c[..., :3], cm[..., :3], True),
        ):
            x, support = raw[..., -w:, :], mask[..., -w:, :]
            n = np.maximum(1, support.sum(-2))
            for v in (
                (x * support).sum(-2) / n,
                np.sqrt((x * x * support).sum(-2) / n),
                support.mean(-2),
            ):
                cols.append(broadcast(v) if shared else v)
    return np.concatenate(cols, axis=-1).astype(np.float64)


@torch.no_grad()
def collect(data, models, ids):
    storage = {}

    def keep(k, val):
        storage.setdefault(k, []).append(val.reshape((-1,) + val.shape[2:]))

    for i in range(0, len(ids), 8):
        ts = ids[i : i + 8]
        histories = [data.batch(ts, lead) for lead in (0, 1)]
        label = tensor_batch(data.labels(ts))
        target = packet_targets(
            models["EMA"], label, tensor_batch(histories[1])["beta"]
        )
        w, risk_mask = (
            target["weights"].numpy().astype(float),
            target["behavior_mask"][..., 0].numpy(),
        )
        w /= np.maximum(1e-12, w.sum(axis=(1, 2), keepdims=True))
        risk_weights = risk_mask / np.maximum(1, risk_mask.sum(1, keepdims=True))
        for h in histories:
            tensors = tensor_batch(h)
            keep("raw", summaries(h))
            for a, model in models.items():
                keep(a, model.encode(tensors)["hidden"].numpy().astype(float))
            for k in ("queries", "slopes"):
                keep(k, target[k].numpy().astype(float))
            keep("w", w)
            keep("rw", risk_weights)
            keep("risk", target["behavior"][..., 0].numpy().astype(float))
    return {k: np.concatenate(v) for k, v in storage.items()}


def features(d, kind):
    return np.concatenate([d[k] for k in kind.split("+")], axis=1)


def design(dataset, kind):
    ref = dataset["fit"]
    w = ref["w"].sum(1)
    x = features(ref, kind)
    center = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - center) ** 2, axis=0, weights=w))
    keep = scale > 1e-7
    values = {}
    for stage, d in dataset.items():
        x = (features(d, kind)[:, keep] - center[keep]) / scale[keep]
        values[stage] = np.column_stack([np.ones(len(x)), x])
    return values


def slope_normal(x, d):
    q, w, y = d["queries"], d["w"], d["slopes"]
    gram = np.einsum("ndi,nd,ndj->nij", q, w, q)
    blocks = [[x.T @ (gram[:, i, j, None] * x) for j in range(3)] for i in range(3)]
    rhs = (np.einsum("nd,nd,ndi->ni", w, y, q).T @ x).reshape(-1)
    return np.block(blocks) / w.sum(), rhs / w.sum()


def risk_normal(x, d):
    w = d["rw"]
    return (x.T @ (w[:, None] * x)) / w.sum(), (x.T @ (w * d["risk"])) / w.sum()


def mse(x, d, param, task):
    if task == "slope":
        projected = np.einsum("ni,ndi->nd", x @ param.reshape(3, -1).T, d["queries"])
        return float(np.average((projected - d["slopes"]) ** 2, weights=d["w"]))
    return float(np.average((x @ param - d["risk"]) ** 2, weights=d["rw"]))


def repair(dataset, task, x):
    ref = dataset["fit"]
    gram, rhs = (slope_normal if task == "slope" else risk_normal)(x["fit"], ref)
    penalty = np.ones(len(rhs))
    penalty[:: x["fit"].shape[1]] = 0
    penalties = ["zero"] + list(PENALTIES)
    best = None
    for alpha in penalties:
        param = (
            np.zeros_like(rhs)
            if alpha == "zero"
            else solve(gram + np.diag(alpha * penalty), rhs, assume_a="pos")
        )
        val = mse(x["select"], dataset["select"], param, task)
        if best is None or val < best[0]:
            best = val, alpha, param
    val, alpha, param = best
    return {
        "selection_mse": val,
        "penalty": alpha,
        "score_mse": mse(x["score"], dataset["score"], param, task),
        "zero_score_mse": mse(x["score"], dataset["score"], np.zeros_like(param), task),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = CompanyData(PROJECT, RUN / "inputs_final")
    output = {}
    for seed in SEEDS:
        models = {
            a: load_model(data, RUN / "fits" / a / f"seed_{seed}")[0]
            for a in ("K", "EMA")
        }
        dataset = {
            stage: collect(data, models, data.stages[stage])
            for stage in ("fit", "select", "score")
        }
        result = {}
        for kind in ("raw", "K", "EMA", "raw+K", "raw+EMA"):
            x = design(dataset, kind)
            result[kind] = {
                task: repair(dataset, task, x) for task in ("slope", "log_variation")
            }
        output[seed] = result
        print(
            seed,
            {k: round(v["slope"]["score_mse"], 6) for k, v in result.items()},
            flush=True,
        )
    (HERE / "state_review.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
