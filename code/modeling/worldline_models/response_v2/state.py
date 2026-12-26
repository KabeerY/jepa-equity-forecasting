"""Small shared temporal encoder and response head, initially exercised on fixtures."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class HistoryBatch:
    values: Tensor  # B,N,L,12; channel zero is return in fixed train units.
    mask: Tensor
    age: Tensor
    context: Tensor  # B,L,12; first three channels are fixed-coordinate factors.
    context_mask: Tensor
    context_age: Tensor
    present: Tensor  # B,N
    lead: Tensor  # B
    past_responses: Tensor | None = (
        None  # Explicit fixed-unit returns, separate from normalized features.
    )
    factor_history: Tensor | None = (
        None  # Frozen anchor coordinates, separate from market features.
    )
    peer_eligible: Tensor | None = None  # Held-out issuers never enter fitted peer statistics.


class PatchTower(nn.Module):
    def __init__(self, length: int = 126, width: int = 64):
        super().__init__()
        self.length, self.width = length, width
        self.project = nn.Linear(6 * 36, width)
        self.position = nn.Parameter(torch.zeros(1, length // 6, width))
        block = nn.TransformerEncoderLayer(
            width, 4, 128, dropout=0, activation="gelu", batch_first=True, norm_first=True
        )
        self.temporal = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, values: Tensor, mask: Tensor, age: Tensor) -> Tensor:
        if values.shape[-2:] != (self.length, 12) or mask.shape != values.shape:
            raise ValueError("history_shape_mismatch")
        observed = mask.bool() & torch.isfinite(values)
        clean = torch.where(observed, values, 0)
        channels = torch.cat(
            [clean, observed.to(clean.dtype), torch.where(observed, age, 0).clamp(0, 252) / 252],
            dim=-1,
        )
        flat = channels.reshape(-1, self.length // 6, 216)
        h = self.project(flat) + self.position
        causal = torch.ones(h.shape[1], h.shape[1], dtype=torch.bool, device=h.device).triu(1)
        # Missing channels enter as masks; causal patches retain the declared time grid.
        output = self.norm(self.temporal(h, mask=causal)[:, -1])
        valid = observed.reshape(-1, self.length * 12).any(dim=-1)
        return output * valid[:, None]


class ResponseCore(nn.Module):
    def __init__(self, anchors: Tensor, bandwidth: float, width: int = 64):
        super().__init__()
        if anchors.ndim != 2 or anchors.shape[1] != 3 or bandwidth <= 0:
            raise ValueError("Invalid anchor reference")
        self.register_buffer("anchors", anchors.detach().clone())
        self.register_buffer("bandwidth", torch.tensor(float(bandwidth)))
        self.asset = PatchTower(width=width)
        self.market = PatchTower(width=width)
        self.value_map = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 16))
        self.teacher = copy.deepcopy(self.value_map)
        self.teacher.requires_grad_(False)
        self.fuse = nn.Linear(width + len(anchors) * 16, width)
        self.head = nn.Sequential(nn.Linear(3 * width + 1, 128), nn.GELU(), nn.Linear(128, 5))
        self.predictor = nn.Sequential(nn.Linear(2 * width + 4, 64), nn.GELU(), nn.Linear(64, 16))

    def _weights(self, factors: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        # B,N,T,3 → B,N,K,T. Factors are already in the frozen reference units.
        distance = ((factors[:, :, None] - self.anchors[None, None, :, None]) ** 2).sum(-1)
        logits = -distance / (2 * self.bandwidth**2)
        safe = logits.masked_fill(~valid[:, :, None], -1e30)
        weights = torch.softmax(safe, -1) * valid[:, :, None]
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        ess = 1 / weights.square().sum(-1).clamp_min(1e-12)
        nearest = distance.masked_fill(~valid[:, :, None], torch.inf).amin(-1)
        support = (ess >= 4) & (nearest <= self.bandwidth**2) & (valid.sum(-1)[:, :, None] >= 12)
        return weights, support

    def encode(self, batch: HistoryBatch) -> tuple[Tensor, Tensor, Tensor]:
        b, n, length, _ = batch.values.shape
        asset = self.asset(batch.values, batch.mask, batch.age).reshape(b, n, -1)
        context = self.market(batch.context, batch.context_mask, batch.context_age)
        factor_history = (
            batch.context[..., :3] if batch.factor_history is None else batch.factor_history
        )
        factors = factor_history[:, None].expand(-1, n, -1, -1)
        valid = batch.mask[..., 0].bool() & batch.context_mask[..., :3].all(-1)[:, None]
        valid = valid & torch.isfinite(factors).all(-1) & torch.isfinite(batch.values[..., 0])
        factors = torch.nan_to_num(factors)
        weights, support = self._weights(factors, valid)
        raw_responses = (
            batch.values[..., 0] if batch.past_responses is None else batch.past_responses
        )
        responses = torch.where(valid, raw_responses, 0)
        value_tokens = self.value_map(responses[..., None])
        tokens = torch.einsum("bnkt,bntv->bnkv", weights, value_tokens) * support[..., None]
        z = self.fuse(torch.cat([asset, tokens.flatten(-2)], -1))
        z = z * batch.present[..., None]
        peers = (
            batch.present if batch.peer_eligible is None else batch.present & batch.peer_eligible
        )
        count = peers.sum(1, keepdim=True).clamp_min(1)
        pool = (z * peers[..., None]).sum(1) / count
        return z, context, pool

    def parameters_at_issue(self, batch: HistoryBatch) -> tuple[Tensor, Tensor, Tensor]:
        z, context, pool = self.encode(batch)
        b, n, _ = z.shape
        combined = torch.cat(
            [
                z,
                context[:, None].expand(-1, n, -1),
                pool[:, None].expand(-1, n, -1),
                batch.lead[:, None, None].expand(-1, n, -1),
            ],
            -1,
        )
        output = self.head(combined)
        # Coefficients here use fixture/train-normalized return units.
        return (
            0.25 * torch.tanh(output[..., 0]),
            output[..., 1:4],
            F.softplus(output[..., 4]) + 0.05,
        )

    def draw(
        self, batch: HistoryBatch, factors: Tensor, residual: Tensor, direct: bool = False
    ) -> Tensor:
        a, beta, scale = self.parameters_at_issue(batch)
        mean = a[:, None, :, None]
        if not direct:
            mean = mean + torch.einsum("bshf,bnf->bsnh", factors, beta)
        # A real experiment must supply frozen fit scales. 0.01 is fixture-only.
        return ((mean + scale[:, None, :, None] * residual) * 0.01).clamp_min(-1)

    def embedding_loss(
        self, batch: HistoryBatch, future_factors: Tensor, future_returns: Tensor
    ) -> Tensor:
        z, c, _ = self.encode(batch)
        b, n, width = z.shape
        k = len(self.anchors)
        factors = future_factors[:, None].expand(-1, n, -1, -1)
        valid = torch.isfinite(future_returns) & torch.isfinite(factors).all(-1)
        factors = torch.nan_to_num(factors)
        weights, support = self._weights(factors, valid)
        with torch.no_grad():
            values = self.teacher(torch.nan_to_num(future_returns)[..., None])
            targets = torch.einsum("bnkt,bntv->bnkv", weights, values)
        predictor_inputs = torch.cat(
            [
                z[:, :, None].expand(-1, -1, k, -1),
                c[:, None, None].expand(-1, n, k, -1),
                self.anchors[None, None].expand(b, n, -1, -1),
                batch.lead[:, None, None, None].expand(-1, n, k, -1),
            ],
            -1,
        )
        error = (self.predictor(predictor_inputs) - targets).square().mean(-1)
        count = support.sum(-1)
        per_asset = (error * support).sum(-1) / count.clamp_min(1)
        eligible = (count > 0) & batch.present
        per_date = (per_asset * eligible).sum(-1) / eligible.sum(-1).clamp_min(1)
        return per_date.mean()

    @torch.no_grad()
    def update_teacher(self, momentum: float = 0.99) -> None:
        for teacher, student in zip(
            self.teacher.parameters(), self.value_map.parameters(), strict=True
        ):
            teacher.lerp_(student, 1 - momentum)
