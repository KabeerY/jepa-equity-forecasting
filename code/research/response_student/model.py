"""Identical historical predictor; only the training auxiliary target changes."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from behavior_completion.model import PooledMoments
from information_expansion.model import Encoder

WEIGHTS = torch.tensor([1 / 12, 1 / 12, 1 / 12, 0.25, 0.25, 1 / 12, 1 / 12, 1 / 12])


class QueryHead(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.query = nn.Linear(3, 64, bias=False)
        self.net = nn.Sequential(
            nn.Linear(131, 128), nn.GELU(), nn.Linear(128, outputs)
        )

    def forward(self, z, query):
        if query.ndim == 2:
            query = query[None].expand(len(z), -1, -1)
        query = query.clamp(-8, 8)
        state = z[:, None].expand(-1, query.shape[1], -1)
        return self.net(torch.cat((state, query, state * self.query(query)), -1))


def conditional_per_row(prediction, truth, mask, huber=False):
    error = (
        F.huber_loss(prediction, truth, reduction="none", delta=2)
        if huber
        else (prediction - truth).square()
    )
    count = mask.sum(1)
    coordinate = (error * mask).sum(1) / count.clamp_min(1)
    available = count > 0
    return (coordinate * available).sum(1) / available.sum(1).clamp_min(1)


def forecast_per_row(prediction, truth, mask, huber=False):
    error = (
        F.huber_loss(prediction, truth, reduction="none", delta=2)
        if huber
        else (prediction - truth).square()
    )
    weight = mask * WEIGHTS.to(prediction)
    return (error * weight).sum(1) / weight.sum(1).clamp_min(1e-10)


class Student(nn.Module):
    def __init__(self, queries):
        super().__init__()
        self.encoder = Encoder(64)
        self.packet_teacher = copy.deepcopy(self.encoder).requires_grad_(False)
        self.forecast = nn.Linear(64, 8)
        self.conditional = QueryHead(4)
        self.auxiliary = QueryHead(8)
        self.packet_moments = PooledMoments(64)
        self.register_buffer("queries", torch.as_tensor(queries, dtype=torch.float32))
        rng = torch.Generator().manual_seed(151115)
        projection, _ = torch.linalg.qr(
            torch.randn(256, 64, generator=rng), mode="reduced"
        )
        self.register_buffer("packet_projection", projection.T)

    def serve(self, history, queries=None):
        state = self.encoder(history)
        return {
            "state": state,
            "forecast": self.forecast(state),
            "conditional": self.conditional(
                state, self.queries if queries is None else queries
            ),
        }

    def losses(self, batch, arm):
        state = self.encoder(batch["history"])
        forecast = forecast_per_row(
            self.forecast(state), batch["q"], batch["valid"], True
        )
        conditional = conditional_per_row(
            self.conditional(state, batch["f"]),
            batch["conditional"],
            batch["conditional_mask"],
            True,
        )
        observed = ((forecast + conditional) * batch["row_weight"]).sum()
        with torch.no_grad():
            packet = self.packet_teacher(batch["future"])
            if arm == "P":
                normalized = self.packet_moments.normalize(packet)
                target = (normalized @ self.packet_projection).reshape(-1, 32, 8)
                mask = torch.ones(len(state), 8, dtype=torch.bool)
            elif arm in ("F", "J"):
                target, mask = batch["auxiliary"], batch["auxiliary_mask"]
            else:
                target, mask = (
                    torch.zeros(len(state), 32, 8),
                    torch.ones(len(state), 8, dtype=torch.bool),
                )
        error = (self.auxiliary(state, self.queries) - target.detach()).square().mean(1)
        per = (error * mask).sum(1) / mask.sum(1).clamp_min(1)
        aux = (per * batch["row_weight"]).sum()
        return observed, aux, packet

    @torch.no_grad()
    def after_step(self, packet):
        self.packet_moments.update(packet, 0.01)
        for target, online in zip(
            self.packet_teacher.parameters(), self.encoder.parameters(), strict=True
        ):
            target.mul_(0.995).add_(online, alpha=0.005)


def gradient_ratio(observed, auxiliary, model):
    params = list(model.encoder.parameters())
    a = torch.autograd.grad(observed, params, retain_graph=True)
    b = torch.autograd.grad(auxiliary, params, retain_graph=True)
    aa = sum(x.square().sum() for x in a)
    bb = sum(x.square().sum() for x in b)
    dot = sum((x * y).sum() for x, y in zip(a, b))
    assert bb > 1e-20 and torch.isfinite(bb)
    return {
        "observable_norm": float(aa.sqrt()),
        "auxiliary_norm": float(bb.sqrt()),
        "cosine": float(dot / (aa * bb).sqrt().clamp_min(1e-20)),
    }


def initialize(seed, queries):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Student(queries)
    return model, torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)


def update(model, optimizer, batch, arm, weight, step, diagnostic=False):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    observed, aux, packet = model.losses(batch, arm)
    metrics = {}
    if arm != "D" and (step == 20 or diagnostic):
        metrics = gradient_ratio(observed, aux, model)
    if step == 20 and arm != "D":
        weight = min(1.0, 0.25 * metrics["observable_norm"] / metrics["auxiliary_norm"])
    value = observed + weight * aux
    assert torch.isfinite(value)
    value.backward()
    assert all(p.grad is None for p in model.packet_teacher.parameters())
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    model.after_step(packet)
    return weight, {
        "loss": float(value.detach()),
        "observable": float(observed.detach()),
        "auxiliary": float(aux.detach()),
        "weight": weight,
        **metrics,
    }
