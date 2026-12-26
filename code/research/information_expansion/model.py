"""Matched observable and conditional-JEPA computation for the readiness profile."""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F


class Encoder(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.patch = nn.Linear(6 * 40, width)
        self.cls = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.position = nn.Parameter(torch.randn(1, 23, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, 4, 2 * width, dropout=0, batch_first=True, norm_first=True
        )
        self.temporal = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.static = nn.Sequential(
            nn.Linear(61, width), nn.GELU(), nn.Linear(width, width)
        )
        self.fuse = nn.Sequential(
            nn.Linear(2 * width, width), nn.GELU(), nn.LayerNorm(width)
        )

    def forward(self, h):
        stock, mask = h["stock"], h["stock_mask"]
        n, length = stock.shape[:2]
        context = h["context"]
        cm = h["context_mask"]
        if context.ndim == 2:
            context = context[None].expand(n, -1, -1)
            cm = cm[None].expand(n, -1, -1)
        x = torch.cat([stock, mask.to(stock.dtype), context, cm.to(stock.dtype)], -1)
        if length % 6:
            x = F.pad(x, (0, 0, 0, 6 - length % 6))
        tokens = self.patch(x.reshape(n, -1, 240))
        tokens = torch.cat([self.cls.expand(n, -1, -1), tokens], 1)
        z = self.temporal(tokens + self.position[:, : tokens.shape[1]])[:, 0]
        ca = h["context_age"]
        if ca.ndim == 1:
            ca = ca[None].expand(n, -1)
        static = torch.cat(
            [
                h["facts"],
                h["facts_mask"].to(stock.dtype),
                h["facts_known"].to(stock.dtype),
                h["facts_age"],
                h["facts_period_age"],
                h["stock_age"],
                ca,
                h["counts"][:, None],
            ],
            -1,
        )
        return self.fuse(torch.cat([z, self.static(static)], -1))


def leave_issuer_out(targets, issuer_groups, allowed=None):
    """Unnormalized means: own lineage never enters its condition or its scale."""
    if allowed is None:
        allowed = torch.ones(len(targets), dtype=torch.bool, device=targets.device)
    keep = (issuer_groups[:, None] != issuer_groups[None, :]) & allowed[None, :]
    count = keep.sum(1)
    mean = keep.to(targets.dtype) @ targets / count.clamp_min(1)[:, None]
    return mean, count >= 2


class MatchedModel(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.encoder = Encoder(width)
        self.teacher = copy.deepcopy(self.encoder).requires_grad_(False)
        self.condition_projector = nn.Linear(width, 1, bias=False)
        self.observable = nn.Linear(width, 8)
        self.observable_loading = nn.Linear(width, 8)
        self.latent = nn.Linear(width, width)
        self.latent_loading = nn.Linear(width, width)
        self.register_buffer("target_mean", torch.zeros(width))
        self.register_buffer("target_var", torch.ones(()))
        self.register_buffer("condition_mean", torch.zeros(width))
        self.register_buffer("condition_var", torch.ones(()))
        generator = torch.Generator().manual_seed(141114)
        fixed = torch.randn(40, width, generator=generator) / 40**0.5
        self.register_buffer("fixed_projection", fixed)
        self.register_buffer("fixed_mean", torch.zeros(width))
        self.register_buffer("fixed_var", torch.ones(()))

    def serve(self, history):
        z = self.encoder(history)
        return {"state": z, "observable": self.observable(z)}

    def training_loss(
        self,
        history,
        future_view,
        q,
        valid,
        issuer_groups,
        scored,
        *,
        auxiliary="none",
        aux_weight=0,
    ):
        z = self.encoder(history)
        fixed_target = None
        with torch.no_grad():
            u = self.teacher(future_view)
            c, condition_valid = leave_issuer_out(u, issuer_groups)
            # These buffers describe previous fit batches; current own targets cannot
            # leak through current-batch centering after leave-one-out exclusion.
            standardized_c = (
                c - self.condition_mean.detach().clone()
            ) / self.condition_var.detach().clone().clamp_min(1e-5).sqrt()
            target = (
                u - self.target_mean.detach().clone()
            ) / self.target_var.detach().clone().clamp_min(1e-5).sqrt()
            if auxiliary == "fixed":
                fixed_input = torch.cat(
                    [
                        future_view["stock"][..., 0],
                        future_view["stock_mask"][..., 0].to(u.dtype),
                    ],
                    -1,
                )
                fixed_target = fixed_input @ self.fixed_projection
                target = (
                    fixed_target - self.fixed_mean.detach().clone()
                ) / self.fixed_var.detach().clone().clamp_min(1e-5).sqrt()
        factor = self.condition_projector(standardized_c.detach())
        base = self.observable(z)
        conditional = base + self.observable_loading(z) * factor
        weights = torch.tensor(
            [1 / 12, 1 / 12, 1 / 12, 0.25, 0.25, 1 / 12, 1 / 12, 1 / 12],
            device=z.device,
        )
        eligible = valid & scored[:, None] & condition_valid[:, None]
        per = (0.25 * (base - q).square() + 0.75 * (conditional - q).square()) * weights
        obs = torch.where(eligible, per, 0).sum() / (
            eligible * weights
        ).sum().clamp_min(1e-8)
        a = self.latent(z)
        b = a + self.latent_loading(z) * factor
        latent_per = (0.25 * (a - target).square() + 0.75 * (b - target).square()).mean(
            -1
        )
        latent_mask = scored & condition_valid
        latent = latent_per[latent_mask].mean()
        return obs + aux_weight * latent, {
            "observable_loss": obs,
            "latent_loss": latent,
            "teacher_variance": u.var(0, unbiased=False).mean(),
            "condition_valid": condition_valid,
            "future_targets": u.detach(),
            "future_conditions": c.detach(),
            "fixed_targets": fixed_target,
        }

    @torch.no_grad()
    def after_step(self, stats, rate=0.995):
        if stats.get("fixed_targets") is not None:
            v = stats["fixed_targets"]
            self.fixed_mean.lerp_(v.mean(0), 0.05)
            self.fixed_var.lerp_(v.var(0, unbiased=False).mean().clamp_min(1e-5), 0.05)
        for target, online in zip(
            self.teacher.parameters(), self.encoder.parameters(), strict=True
        ):
            target.mul_(rate).add_(online, alpha=1 - rate)
        for prefix, values in (
            ("target", stats["future_targets"]),
            ("condition", stats["future_conditions"]),
        ):
            mean = values.mean(0)
            var = values.var(0, unbiased=False).mean().clamp_min(1e-5)
            getattr(self, prefix + "_mean").lerp_(mean, 0.05)
            getattr(self, prefix + "_var").lerp_(var, 0.05)


def tensor_history(history, device="cpu"):
    return {k: torch.as_tensor(v, device=device) for k, v in history.items()}


def future_history(returns, normalization, device="cpu"):
    r = torch.as_tensor(returns, device=device, dtype=torch.float32)
    n, length = r.shape
    values = torch.zeros(n, length, 12, device=device)
    mask = torch.zeros_like(values, dtype=torch.bool)
    good = torch.isfinite(r)
    values[..., 0] = torch.where(
        good,
        (
            (r - normalization["stock"]["center"][0])
            / normalization["stock"]["scale"][0]
        ).clamp(-10, 10),
        0,
    )
    mask[..., 0] = good
    return {
        "stock": values,
        "stock_mask": mask,
        "context": torch.zeros(length, 8, device=device),
        "context_mask": torch.zeros(length, 8, device=device, dtype=torch.bool),
        "facts": torch.zeros(n, 8, device=device),
        "facts_mask": torch.zeros(n, 8, device=device, dtype=torch.bool),
        "facts_known": torch.zeros(n, 8, device=device, dtype=torch.bool),
        "facts_age": torch.zeros(n, 8, device=device),
        "facts_period_age": torch.zeros(n, 8, device=device),
        "stock_age": torch.zeros(n, 12, device=device),
        "context_age": torch.zeros(8, device=device),
        "counts": torch.zeros(n, device=device),
    }
