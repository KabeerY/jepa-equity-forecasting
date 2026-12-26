"""Future-packet measurement with excitation-aware directional and independent endpoint masks."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def canonical_directions(eigenvalues, vectors):
    """Fix eigenvector signs and use coordinate projections inside near-tied spaces."""
    queries = vectors.transpose(-1, -2).clone()
    indices = queries.abs().argmax(-1, keepdim=True)
    queries *= queries.gather(-1, indices).sign()
    flat_q = queries.reshape(-1, 3, 3)
    flat_e = eigenvalues.reshape(-1, 3)
    for row in (
        torch.nonzero(
            (flat_e[:, 1:] - flat_e[:, :-1]).abs().amin(-1)
            <= 1e-5 * flat_e.abs().amax(-1).clamp_min(1),
            as_tuple=False,
        )
        .flatten()
        .tolist()
    ):
        eig, q = flat_e[row], flat_q[row]
        tolerance = 1e-5 * eig.abs().max().clamp_min(1)
        start = 0
        while start < 3:
            end = start + 1
            while end < 3 and abs(eig[end] - eig[end - 1]) <= tolerance:
                end += 1
            if end - start > 1:
                projector = q[start:end].T @ q[start:end]
                basis = []
                for axis in range(3):
                    v = projector[:, axis].clone()
                    for prior in basis:
                        v -= (v @ prior) * prior
                    norm = v.norm()
                    if norm > 1e-5:
                        basis.append(v / norm)
                    if len(basis) == end - start:
                        break
                q[start:end] = torch.stack(basis)
            start = end
    return queries


@torch.no_grad()
def packet_targets(model, labels, reference_beta):
    r, factors = labels["daily"], labels["factors"]
    valid = labels["daily_valid"].bool()
    b, n, days = r.shape
    x = (factors - model.factor_center) / model.factor_scale
    x = x[:, None].expand(-1, n, -1, -1)
    residual = (
        r - torch.einsum("bth,bnh->bnt", factors - model.factor_center, reference_beta)
    ) / model.return_unit
    count = valid.sum(-1).clamp_min(1)
    xm = torch.where(valid[..., None], x, 0).sum(-2) / count[..., None]
    ym = torch.where(valid, residual, 0).sum(-1) / count
    xc = torch.where(valid[..., None], x - xm[..., None, :], 0)
    yc = torch.where(valid, residual - ym[..., None], 0)
    gram = xc.transpose(-1, -2) @ xc
    cross = (xc * yc[..., None]).sum(-2)
    beta = torch.linalg.solve(gram + 4 * torch.eye(3, device=r.device), cross[..., None])[..., 0]
    eigenvalues, vectors = torch.linalg.eigh(gram)
    queries = canonical_directions(eigenvalues, vectors)
    supported = (eigenvalues / count[..., None] >= 0.10) & (count[..., None] >= 12)
    weights = eigenvalues / (eigenvalues + 4) * supported
    slopes = (queries * beta[..., None, :]).sum(-1)
    variation = torch.where(valid, residual.square(), 0).sum(-1) / count
    downside = torch.where(valid, residual.clamp_max(0).square(), 0).sum(-1) / count
    wealth = torch.cumprod(1 + r, -1)
    full = valid.all(-1)
    running = torch.cat([torch.ones_like(wealth[..., :1]), wealth], -1).cummax(-1).values[..., 1:]
    drawdown = (wealth / running.clamp_min(1e-10) - 1).amin(-1)
    units = model.return_unit
    behavior = torch.stack(
        [
            torch.log(variation + 1e-5),
            downside,
            drawdown / (units * 20**0.5),
            labels["returns"][..., 1] / (units * 5**0.5),
            labels["returns"][..., 2] / (units * 20**0.5),
        ],
        -1,
    )
    behavior_mask = torch.stack(
        [
            count >= 12,
            count >= 12,
            full,
            labels["horizon_valid"][..., 1].bool(),
            labels["horizon_valid"][..., 2].bool(),
        ],
        -1,
    )
    behavior = (behavior - model.behavior_center) / model.behavior_scale
    packet = torch.cat([residual[..., None], x], -1)
    return {
        "packet": packet,
        "mask": valid,
        "queries": queries,
        "slopes": slopes,
        "weights": weights,
        "supported": supported,
        "behavior": behavior,
        "behavior_mask": behavior_mask,
    }


def masked_mean(error, mask):
    weight = mask.to(error.dtype)
    # Date weighting, then supported issuers/observables within a date.
    axes = tuple(range(1, error.ndim))
    numerator, denominator = (error * weight).sum(axes), weight.sum(axes)
    good = denominator > 0
    return (numerator / denominator.clamp_min(1))[good].mean() if good.any() else error.sum() * 0


def decoder_loss(model, target):
    directional, behavior = model.packet(target["packet"], target["mask"], target["queries"])
    projected = model.direction_decoder(directional)[..., 0]
    decoded = model.behavior_decoder(behavior)
    loss = masked_mean(
        F.huber_loss(projected, target["slopes"], reduction="none"), target["weights"]
    )
    loss = loss + masked_mean(
        F.huber_loss(decoded, target["behavior"], reduction="none"), target["behavior_mask"]
    )
    return loss, {"directional": projected, "behavior": decoded}


def auxiliary_loss(model, state, target):
    direction, behavior = model.codes(state, target["queries"])
    if model.arm in ("D", "K"):
        return state["hidden"].sum() * 0
    if model.arm == "EMA":
        with torch.no_grad():
            td, tb = model.teacher(target["packet"], target["mask"], target["queries"])
            td = (td - model.code_direction_center) / model.code_direction_scale
            tb = (tb - model.code_behavior_center) / model.code_behavior_scale
        return masked_mean((direction - td).square().mean(-1), target["weights"]) + masked_mean(
            (behavior - tb).square().mean(-1), target["behavior_mask"].all(-1)
        )
    if model.arm == "FIXED":
        fixed = torch.zeros_like(direction)
        fixed[..., 0] = target["slopes"]
        rotated = target["behavior"] @ model.fixed_behavior_rotation.T
        return masked_mean((direction - fixed).square().mean(-1), target["weights"]) + masked_mean(
            (behavior - rotated).square().mean(-1), target["behavior_mask"].all(-1)
        )
    # Equal-information direct multi-task objective, without a learned target space.
    return masked_mean(
        F.huber_loss(direction[..., 0], target["slopes"], reduction="none"), target["weights"]
    ) + masked_mean(
        F.huber_loss(behavior, target["behavior"], reduction="none"), target["behavior_mask"]
    )
