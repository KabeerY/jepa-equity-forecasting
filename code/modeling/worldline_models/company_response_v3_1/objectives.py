"""Matched observable losses, complete fixed legs and separate teacher supervision."""

from __future__ import annotations

import numpy as np
import torch

from ..response_v2.objectives import query_weights
from .teacher import auxiliary_loss, masked_mean, packet_targets


def tensor_batch(batch, device="cpu"):
    result = {}
    for name, value in batch.items():
        a = np.asarray(value)
        result[name] = torch.as_tensor(
            a.copy(), dtype=torch.bool if a.dtype == bool else torch.float32, device=device
        )
    return result


def fair_crps(draws, target):
    """Scenario axis last; the finite-ensemble spread term excludes self-pairs."""
    count = draws.shape[-1]
    ordered = draws.sort(-1).values
    weights = 2 * torch.arange(count, device=draws.device, dtype=draws.dtype) - count + 1
    spread = (ordered * weights).sum(-1) / max(count * (count - 1), 1)
    return (draws - target[..., None]).abs().mean(-1) - spread


def bank(data, kind="train"):
    indices = np.flatnonzero(data.fit_assets)
    queries = query_weights(tuple(np.asarray(data.asset_ids)[indices]))[kind]
    weights = np.zeros((len(queries), len(data.asset_ids)))
    for j, q in enumerate(queries):
        weights[j, indices] = q["weights"]
    return weights


def joint_loss(terminal, labels, weights, scales):
    # All original nonzero legs must have that particular horizon's target.
    w = torch.as_tensor(weights, dtype=terminal.dtype, device=terminal.device)
    target = torch.einsum("bnh,qn->bqh", labels["returns"], w)
    forecast = torch.einsum("bsnh,qn->bqhs", terminal, w)
    missing = torch.einsum(
        "bnh,qn->bqh",
        (~labels["horizon_valid"].bool()).to(terminal.dtype),
        (w != 0).to(terminal.dtype),
    )
    unit = torch.einsum("nh,qn->qh", scales, w.abs()).clamp_min(1e-5)
    return masked_mean(fair_crps(forecast, target) / unit, missing == 0)


def observable_loss(
    model, state, labels, factors, residual, lead, scales, weights, conditional_residual=None
):
    paths = model.paths(state, factors, residual, lead=lead)
    terminal = torch.cumprod(1 + paths, -1)[..., [0, 4, 19]] - 1
    stock = masked_mean(
        fair_crps(terminal.permute(0, 2, 3, 1), labels["returns"]) / scales, labels["horizon_valid"]
    )
    joint = joint_loss(terminal, labels, weights, scales)
    real = labels["factors"][:, None].expand(-1, residual.shape[1], -1, -1)
    conditional_noise = residual if conditional_residual is None else conditional_residual
    conditional = model.paths(state, real, conditional_noise[..., :20], conditional=True)
    daily_scale = scales[:, 0, None]
    condition = masked_mean(
        fair_crps(conditional.permute(0, 2, 3, 1), labels["daily"]) / daily_scale,
        labels["daily_valid"],
    )
    return stock + 0.25 * joint + 0.5 * condition, {
        "stock": stock,
        "joint": joint,
        "conditional": condition,
    }


def paired_objective(
    model, histories, labels, scenarios, scales, queries, auxiliary_weight=0.0, target=None
):
    reference = histories[1]["beta"]  # Both issues use exactly the earlier reference packet.
    if target is None:
        target = packet_targets(model, labels, reference)
    proper, auxiliary, components = [], [], []
    for lead, history in enumerate(histories):
        state = model.encode(history)
        f, e = scenarios[lead][:2]
        ce = scenarios[lead][2] if len(scenarios[lead]) == 3 else None
        loss, detail = observable_loss(model, state, labels, f, e, lead, scales, queries, ce)
        proper.append(loss)
        auxiliary.append(auxiliary_loss(model, state, target))
        components.append(detail)
    proper = torch.stack(proper).mean()
    auxiliary = torch.stack(auxiliary).mean()
    return proper + auxiliary_weight * auxiliary, {
        "proper": proper,
        "auxiliary": auxiliary,
        "target": target,
        "components": components,
    }
