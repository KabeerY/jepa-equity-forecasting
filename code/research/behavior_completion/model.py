"""Reviewed matched learner: fixed-origin activity and between-date running moments."""

from __future__ import annotations

import copy

import torch
from torch import nn

from information_expansion.model import Encoder, leave_issuer_out

OPTIMIZER_UPDATES = 0


class PooledMoments(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("second", torch.ones(()))

    @property
    def variance(self):
        return (self.second - self.mean.square().mean()).clamp_min(1e-5)

    def normalize(self, value):
        return (
            value - self.mean.detach().clone()
        ) / self.variance.detach().clone().sqrt()

    @torch.no_grad()
    def update(self, values, rate):
        self.mean.lerp_(values.mean(0), rate)
        self.second.lerp_(values.square().mean(), rate)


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
        self.target_moments = PooledMoments(width)
        self.condition_moments = PooledMoments(width)
        self.fixed_moments = PooledMoments(width)
        generator = torch.Generator().manual_seed(141114)
        self.register_buffer(
            "fixed_projection", torch.randn(80, width, generator=generator) / 80**0.5
        )

    def serve(self, history):
        z = self.encoder(history)
        return {"state": z, "observable": self.observable(z)}

    def loss(self, batch, auxiliary="none", aux_weight=0.0):
        z = self.encoder(batch["history"])
        with torch.no_grad():
            u = self.teacher(batch["future"])
            c, condition_valid = leave_issuer_out(u, batch["groups"])
            if not condition_valid[batch["scored"]].all():
                raise ValueError(
                    "Insufficient distinct-issuer future condition; no own fallback"
                )
            conditional = self.condition_moments.normalize(c)
            fixed_input = torch.cat(
                [
                    batch["future"]["stock"][..., 0],
                    batch["future"]["stock"][..., 8],
                    batch["future"]["stock_mask"][..., 0].to(u.dtype),
                    batch["future"]["stock_mask"][..., 8].to(u.dtype),
                ],
                -1,
            )
            fixed = fixed_input @ self.fixed_projection
            target = (
                self.fixed_moments.normalize(fixed)
                if auxiliary == "fixed"
                else self.target_moments.normalize(u)
            )
        factor = self.condition_projector(conditional.detach())
        base = self.observable(z)
        prediction = base + self.observable_loading(z) * factor
        error = (
            0.25 * (base - batch["q"]).square()
            + 0.75 * (prediction - batch["q"]).square()
        )
        observable = (
            torch.where(batch["valid"], error, 0) * batch["obs_weights"]
        ).sum()
        latent = self.latent(z)
        latent_conditional = latent + self.latent_loading(z) * factor
        latent_per = (
            0.25 * (latent - target).square()
            + 0.75 * (latent_conditional - target).square()
        ).mean(-1)
        auxiliary_loss = (latent_per * batch["latent_weights"]).sum()
        return observable + aux_weight * auxiliary_loss, {
            "observable_loss": observable,
            "latent_loss": auxiliary_loss,
            "future_targets": u,
            "future_conditions": c,
            "fixed_targets": fixed,
            "full_pool_condition_mean": u.mean(0, keepdim=True),
            "teacher_within_date_variance": u.var(0, unbiased=False).mean(),
            "teacher_condition_valid": condition_valid,
        }

    @torch.no_grad()
    def after_step(self, stats, rate=0.05):
        self.target_moments.update(stats["future_targets"], rate)
        # Full-pool date means define the normalization reference. The actual
        # predictor still receives each scored issuer's leave-lineage-out mean.
        self.condition_moments.update(stats["full_pool_condition_mean"], rate)
        self.fixed_moments.update(stats["fixed_targets"], rate)
        for teacher, online in zip(
            self.teacher.parameters(), self.encoder.parameters(), strict=True
        ):
            teacher.mul_(0.995).add_(online, alpha=0.005)


def gradient_metrics(stats, model):
    parameters = list(model.encoder.parameters())
    a = torch.autograd.grad(
        stats["observable_loss"], parameters, retain_graph=True, allow_unused=True
    )
    b = torch.autograd.grad(
        stats["latent_loss"], parameters, retain_graph=True, allow_unused=True
    )
    aa = sum(v.square().sum() for v in a if v is not None)
    bb = sum(v.square().sum() for v in b if v is not None)
    dot = sum(
        (x * y).sum()
        for x, y in zip(a, b, strict=True)
        if x is not None and y is not None
    )
    return {
        "observable_norm": float(aa.sqrt()),
        "auxiliary_norm": float(bb.sqrt()),
        "cosine": float(dot / (aa * bb).clamp_min(1e-20).sqrt()),
    }


def initialize(seed):
    torch.manual_seed(seed)
    model = MatchedModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    return model, optimizer


def update(model, optimizer, batch, kind, weight, step, diagnostic=False):
    global OPTIMIZER_UPDATES
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss, stats = model.loss(batch, kind, weight)
    metrics = None
    if diagnostic or (step == 20 and kind != "none"):
        metrics = gradient_metrics(stats, model)
    if step == 20 and kind != "none":
        if metrics["auxiliary_norm"] <= 1e-10:
            raise ValueError("Auxiliary path has no usable fit-only encoder gradient")
        weight = min(1.0, 0.25 * metrics["observable_norm"] / metrics["auxiliary_norm"])
        loss = stats["observable_loss"] + weight * stats["latent_loss"]
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite corrected loss; stop without retuning")
    loss.backward()
    if any(p.grad is not None for p in model.teacher.parameters()):
        raise ValueError("Teacher gradient")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    OPTIMIZER_UPDATES += 1
    model.after_step(stats, batch["moment_rate"])
    record = {
        "loss": float(loss.detach()),
        "observable_loss": float(stats["observable_loss"].detach()),
        "within_date_teacher_variance": float(stats["teacher_within_date_variance"]),
        "pooled_teacher_variance": float(model.target_moments.variance),
        "pooled_condition_variance": float(model.condition_moments.variance),
    }
    if metrics is not None:
        record.update(metrics)
        record["weighted_auxiliary_observable_gradient_ratio"] = (
            weight * metrics["auxiliary_norm"] / max(metrics["observable_norm"], 1e-10)
        )
    return weight, record
