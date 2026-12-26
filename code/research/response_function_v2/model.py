"""Differentiable response-function coder with separate EMA target and support."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


def observable(y):
    r, activity = y.unbind(-1)
    return torch.stack(
        (
            r,
            (r.square() - 1) / 2,
            (torch.minimum(r, torch.zeros_like(r)).square() - 0.5) / 1.5,
            activity,
        ),
        -1,
    )


def observable_mask(mask):
    return torch.stack((mask[..., 0], mask[..., 0], mask[..., 0], mask[..., 1]), -1)


def blocked_support(length, device=None):
    # Entire ten-session blocks are disjoint; no held-out outcome enters a solve.
    return ((torch.arange(length, device=device) // 10) % 3) != 1


def solve_function(basis, features, mask, reference_basis, regularization, prior=None):
    """Independent output masks; no volume mask can remove a return target."""
    k = basis.shape[-1]
    g = reference_basis.T @ reference_basis / len(reference_basis)
    g = g + torch.eye(k, device=basis.device, dtype=basis.dtype) * 1e-3
    gram = torch.einsum("nlk,nld,nlj->ndkj", basis, mask, basis)
    rhs = torch.einsum("nlk,nld,nld->ndk", basis, mask, features)
    if prior is not None:
        rhs = rhs + regularization * (g @ prior).T[None]
    system = gram + regularization * g[None, None]
    coefficient = torch.linalg.solve(system, rhs[..., None]).squeeze(-1)
    return coefficient.transpose(1, 2), system, g


class FunctionCoder(nn.Module):
    def __init__(self, basis_size=8, hidden=64):
        super().__init__()
        self.basis_size = basis_size
        self.driver = nn.Sequential(
            nn.Linear(3, hidden),
            nn.Tanh(),
            nn.Linear(hidden, basis_size - 4),
            nn.Tanh(),
        )
        self.response = nn.Sequential(
            nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, 4), nn.Tanh()
        )
        # No fixed-observable bypass in the learned-feature anchoring decoder.
        self.decoder = nn.Sequential(
            nn.Linear(4, hidden), nn.Tanh(), nn.Linear(hidden, 4)
        )
        self.double()

    def basis(self, f):
        return torch.cat(
            (torch.ones_like(f[..., :1]), f, self.driver(f.clamp(-8, 8))), -1
        )

    def features(self, y):
        return torch.cat((observable(y), self.response(y.clamp(-8, 8))), -1)

    def feature_mask(self, mask):
        return torch.cat(
            (
                observable_mask(mask),
                mask.all(-1, keepdim=True).expand(*mask.shape[:-1], 4),
            ),
            -1,
        )

    def prior(self, reference, queries):
        # Recompute through the same current coordinates. Separate reference
        # episodes/issuers ensure neither a scored episode nor a student self-target.
        with torch.no_grad():
            b = self.basis(reference["f"])[None]
            p = self.features(reference["y"])[None]
            m = self.feature_mask(reference["mask"])[None].to(dtype=torch.float64)
            return solve_function(b, p, m, self.basis(queries), 0.1)[0][0]

    def loss(self, batch, reference, queries, regularization=1.0):
        f, y, mask = batch["f"], batch["y"], batch["mask"]
        support = blocked_support(f.shape[1], f.device)
        b, p = self.basis(f), self.features(y)
        m = self.feature_mask(mask).to(dtype=torch.float64)
        prior = self.prior(reference, queries)
        a, _, _ = solve_function(
            b[:, support],
            p[:, support],
            m[:, support],
            self.basis(queries),
            regularization,
            prior,
        )
        prediction = b[:, ~support] @ a
        target = p[:, ~support].detach()
        weight = m[:, ~support]

        def mse(x, target, observed):
            return ((x - target).square() * observed).sum() / observed.sum().clamp_min(
                1
            )

        point = mse(prediction[..., :4], target[..., :4], weight[..., :4])
        latent = mse(prediction[..., 4:], target[..., 4:], weight[..., 4:])
        decoded = self.decoder(prediction[..., 4:])
        anchoring = mse(decoded, target[..., :4], weight[..., :4])
        codec = mse(self.decoder(p[..., 4:]), p[..., :4].detach(), m[..., :4])
        valid = mask.all(-1)
        z = p[..., 4:][valid]
        variance_floor = (
            torch.relu(0.1 - z.std(0, unbiased=False)).square().mean()
            if len(z)
            else p.sum() * 0
        )
        loss = (
            point
            + 0.25 * latent
            + 0.25 * anchoring
            + 0.25 * codec
            + 0.05 * variance_floor
        )
        return loss, {
            "point": float(point.detach()),
            "latent": float(latent.detach()),
            "decoded": float(anchoring.detach()),
            "codec": float(codec.detach()),
        }

    @torch.no_grad()
    def estimate(
        self, batch, queries, reference, regularization=1.0, support_only=False
    ):
        f, y, mask = batch["f"], batch["y"], batch["mask"]
        if support_only:
            s = blocked_support(f.shape[1], f.device)
            f, y, mask = f[:, s], y[:, s], mask[:, s]
        b, p = self.basis(f), self.features(y)
        m = self.feature_mask(mask).to(dtype=torch.float64)
        bq = self.basis(queries) if queries.ndim == 2 else self.basis(queries)
        common = bq if bq.ndim == 2 else self.basis(reference["queries"])
        prior = self.prior(reference, reference["queries"])
        a, system, g = solve_function(b, p, m, common, regularization, prior)
        bq = bq.expand(len(f), -1, -1) if bq.ndim == 2 else bq
        prediction = bq @ a
        fitted = b @ a
        residual = (p - fitted) * m
        inv = torch.linalg.inv(system)
        h = (
            torch.einsum("nqk,ndkj,nlj->ndql", bq, inv, b)
            * m.transpose(1, 2)[:, :, None]
        )
        influence = h * residual.transpose(1, 2)[:, :, None]
        groups = [influence[..., i : i + 5].sum(-1) for i in range(0, f.shape[1], 5)]
        grouped = torch.stack(groups, -1)
        count = m.sum(1).clamp_min(1)
        edf = torch.einsum(
            "ndij,ndji->nd", inv, system - regularization * g[None, None]
        )
        correction = count / (count - edf).clamp_min(1)
        variance = grouped.square().sum(-1).transpose(1, 2) * correction[:, None]
        if len(groups) > 1:
            variance *= len(groups) / (len(groups) - 1)
        noise = (residual.square().sum(1) / (count - edf).clamp_min(1))[
            :, None
        ].expand_as(variance)
        qinv = torch.einsum("ndkj,nqj->ndqk", inv, bq)
        denominator = torch.einsum("nqk,ndqk->ndq", bq, qinv).clamp_min(1e-9)
        prior_fraction = (
            regularization
            * torch.einsum("ndqi,ij,ndqj->ndq", qinv, g, qinv)
            / denominator
        ).transpose(1, 2)
        centered = f - f.mean(1, keepdim=True)
        covariance = centered.transpose(1, 2) @ centered / max(f.shape[1] - 1, 1)
        covariance += torch.eye(3, device=f.device)[None] * 0.02
        delta = (
            queries[None] - f.mean(1)[:, None]
            if queries.ndim == 2
            else queries - f.mean(1)[:, None]
        )
        distance = torch.einsum(
            "nqi,nij,nqj->nq", delta, torch.linalg.inv(covariance), delta
        )
        supported = (
            (count[:, None] >= 12)
            & (distance[..., None] <= 12)
            & (prior_fraction <= 0.6)
        )
        weight = (1 / (0.05 + variance)).clamp(max=20) * supported
        return {
            "prediction": prediction,
            "mean_variance": variance,
            "outcome_noise": noise,
            "supported": supported,
            "prior_fraction": prior_fraction,
            "weight": weight,
            "coefficients": a,
            "basis_gram": g,
            "distance2": distance,
        }


def make_ema(model):
    target = copy.deepcopy(model)
    target.requires_grad_(False)
    return target


@torch.no_grad()
def update_ema(target, online, rate=0.99):
    for t, p in zip(target.parameters(), online.parameters(), strict=True):
        t.mul_(rate).add_(p, alpha=1 - rate)


def tensor_batch(values, device="cpu"):
    return {
        k: torch.as_tensor(
            np.asarray(v),
            device=device,
            dtype=torch.bool if k == "mask" else torch.float64,
        )
        for k, v in values.items()
        if k in ("f", "y", "mask", "truth", "queries")
    }
