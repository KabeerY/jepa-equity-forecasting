"""Common retained predictor/heads and the four declared objective routes."""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .distributions import log_prob


class Encoder(nn.Module):
    def __init__(self, spec):
        super().__init__()
        d, fs, fc, ff = (
            spec["width"],
            spec["stock_width"],
            spec["context_width"],
            spec["fact_width"],
        )
        self.width, self.backbone, self.patch_size = d, spec["backbone"], spec["patch"]
        self.patch = nn.Linear(2 * (fs + fc) * self.patch_size, d)
        self.filing = nn.Sequential(nn.Linear(5 * ff, d), nn.GELU(), nn.LayerNorm(d))
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.position = nn.Parameter(
            torch.randn(1, 1 + math.ceil(spec["history"] / self.patch_size) + 4, d)
            * 0.02
        )
        if self.backbone == "attention":
            layer = nn.TransformerEncoderLayer(
                d,
                spec["attention_heads"],
                2 * d,
                dropout=0,
                batch_first=True,
                norm_first=True,
            )
            self.temporal = nn.TransformerEncoder(
                layer, spec["blocks"], enable_nested_tensor=False
            )
        elif self.backbone == "gru":
            self.temporal = nn.GRU(
                d, d, num_layers=spec["blocks"], batch_first=True, dropout=0
            )
        elif self.backbone == "tcn":
            self.temporal = nn.ModuleList(
                [nn.Conv1d(d, d, 3, dilation=2**i) for i in range(5)]
            )
        else:
            raise ValueError(self.backbone)
        static = 5 * ff + fs + fc + 1
        self.static = nn.Sequential(nn.Linear(static, d), nn.GELU(), nn.Linear(d, d))
        self.fuse = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.LayerNorm(d))

    def forward(self, h):
        n, length = h["stock"].shape[:2]
        stock_values = torch.where(h["stock_mask"], h["stock"], 0)
        context_values = torch.where(h["context_mask"], h["context"], 0)
        x = torch.cat(
            [
                stock_values,
                h["stock_mask"].to(h["stock"].dtype),
                context_values,
                h["context_mask"].to(h["stock"].dtype),
            ],
            -1,
        )
        padding = (-length) % self.patch_size
        if padding:
            x = F.pad(x, (0, 0, 0, padding))
        tokens = self.patch(x.reshape(n, -1, x.shape[-1] * self.patch_size))
        present = torch.cat([h["stock_mask"], h["context_mask"]], -1).any(-1)
        if padding:
            present = F.pad(present, (0, padding), value=False)
        token_valid = present.reshape(n, -1, self.patch_size).any(-1)
        filed = torch.cat(
            [
                torch.where(h["filing_mask"], h["filing_values"], 0),
                h["filing_mask"].to(x.dtype),
                h["filing_known"].to(x.dtype),
                h["filing_age"],
                h["filing_period_age"],
            ],
            -1,
        )
        filed = self.filing(filed)
        fmask = h["filing_available"]
        fpool = (filed * fmask[..., None]).sum(1) / fmask.sum(
            1, keepdim=True
        ).clamp_min(1)
        if self.backbone == "attention":
            sequence = torch.cat([self.cls.expand(n, -1, -1), tokens, filed], 1)
            valid = torch.cat(
                [
                    torch.ones(n, 1, dtype=torch.bool, device=x.device),
                    token_valid,
                    fmask,
                ],
                1,
            )
            sequence = sequence + self.position[:, : sequence.shape[1]]
            state = self.temporal(sequence, src_key_padding_mask=~valid)[:, 0]
        elif self.backbone == "gru":
            output, _ = self.temporal(tokens)
            state = output[:, -1]
        else:
            sequence = tokens.transpose(1, 2)
            for i, convolution in enumerate(self.temporal):
                sequence = sequence + F.gelu(
                    convolution(F.pad(sequence, (2 * 2**i, 0)))
                )
            state = sequence[:, :, -1]
        static = torch.cat(
            [
                torch.where(h["facts_mask"], h["facts"], 0),
                h["facts_mask"].to(x.dtype),
                h["facts_known"].to(x.dtype),
                h["facts_age"],
                h["facts_period_age"],
                h["stock_age"],
                h["context_age"],
                h["counts"][:, None],
            ],
            -1,
        )
        return self.fuse(torch.cat([state, self.static(static), fpool], -1))


class ForecastModel(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = dict(spec)
        d, p = spec["width"], spec["prior_width"] * 2
        self.encoder = Encoder(spec)
        self.anchor = nn.Sequential(nn.Linear(p + 3, d), nn.GELU(), nn.Linear(d, d))
        self.revision = nn.Sequential(nn.Linear(d + 3, d), nn.GELU(), nn.Linear(d, d))
        self.decoder = nn.Sequential(
            nn.Linear(2 * d + p + 3, d), nn.GELU(), nn.Linear(d, 6)
        )
        self.conditional = nn.Sequential(
            nn.Linear(2 * d + p + 3, d), nn.GELU(), nn.Linear(d, 7)
        )
        self.risk_activity = nn.Sequential(
            nn.Linear(2 * d + p + 3, d), nn.GELU(), nn.Linear(d, 2)
        )
        self.market_loading = nn.Linear(d, d * 6)
        self.fixed_head = nn.Linear(d, 7)
        # Small nonzero final matrices preserve an observable encoder gradient
        # while starting every model close to the fixed financial prior.
        for module in (self.decoder[-1], self.conditional[-1], self.risk_activity[-1]):
            nn.init.normal_(module.weight, std=0.001)
            nn.init.zeros_(module.bias)

    def codes(self, batch):
        z = self.encoder(batch["history"])
        prior = torch.cat(
            [
                torch.where(batch["prior_mask"], batch["prior"], 0),
                batch["prior_mask"].to(z.dtype),
            ],
            -1,
        )
        horizons = torch.eye(3, device=z.device, dtype=z.dtype)[None].expand(
            len(z), -1, -1
        )
        repeated = z[:, None].expand(-1, 3, -1)
        p = prior[:, None].expand(-1, 3, -1)
        anchor = self.anchor(torch.cat([p, horizons], -1))
        revision = self.revision(torch.cat([repeated, horizons], -1))
        code = anchor + revision
        decoded = torch.cat([code, repeated, p, horizons], -1)
        return z, anchor, revision, code, decoded

    def forward(self, batch, condition=None):
        z, anchor, revision, code, decoded = self.codes(batch)
        raw = self.decoder(decoded)
        weights = torch.softmax(raw[..., :2], -1).clamp_min(1e-6)
        weights = weights / weights.sum(-1, keepdim=True)
        horizon = torch.tensor([1.0, 5.0, 20.0], device=z.device, dtype=z.dtype)
        reference = batch["sigma_daily"][:, None] * horizon.sqrt()
        # Bounds are fixed numerical safeguards in log units, identical for all
        # neural arms. The Gaussian mixture retains full real-line support.
        location = 3 * torch.tanh(0.1 * reference[..., None] * raw[..., 2:4] / 3)
        base = torch.tensor([0.6, 1.8], device=z.device, dtype=z.dtype)
        scale = (
            reference[..., None] * base * torch.exp(raw[..., 4:6].clamp(-5, 5))
        ).clamp(0.00001, 3.0)
        risk_activity = self.risk_activity(decoded[:, 2])
        result = {
            "weights": weights,
            "location": location,
            "scale": scale,
            "reference_scale": reference,
            "risk_delta": risk_activity[:, 0],
            "activity": risk_activity[:, 1],
            "state": z,
            "anchor": anchor,
            "revision": revision,
            "code": code,
        }
        if condition is not None:
            conditional = self.conditional(decoded)
            location_mean = (weights * location).sum(-1)
            beta = batch["beta"]
            factor_scale = batch["factor_rms"][:, None] * horizon[None, :, None].sqrt()
            physical = condition[..., :3] * factor_scale
            prior_response = (beta[:, None] * physical).sum(-1)
            correction = reference * (
                conditional[..., 0]
                + (conditional[..., 1:] * condition.detach()).sum(-1)
            )
            result["conditional_location"] = location_mean + prior_response + correction
        return result


def weighted_mean(value, mask, weights):
    weight = weights * mask.to(value.dtype)
    # Globally normalized, group-specific date weights give an unbiased
    # minibatch estimate. Renormalizing by this batch's weights would not.
    return (torch.where(mask, value, 0) * weight).sum() / max(len(value), 1)


class TrainingModel(ForecastModel):
    def __init__(self, spec, target_normal):
        super().__init__(spec)
        self.teacher = copy.deepcopy(self.encoder).requires_grad_(False)
        d = spec["width"]
        self.register_buffer("target_mean", torch.zeros(d))
        self.register_buffer("target_variance", torch.ones(()))
        self.register_buffer("target_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer(
            "fixed_center",
            torch.tensor(target_normal["fixed"]["center"], dtype=torch.float32),
        )
        self.register_buffer(
            "fixed_scale",
            torch.tensor(target_normal["fixed"]["scale"], dtype=torch.float32),
        )
        self.register_buffer(
            "risk_center",
            torch.tensor(target_normal["risk"]["center"], dtype=torch.float32),
        )
        self.register_buffer(
            "risk_scale",
            torch.tensor(target_normal["risk"]["scale"], dtype=torch.float32),
        )
        self.register_buffer(
            "activity_center",
            torch.tensor(target_normal["activity"]["center"], dtype=torch.float32),
        )
        self.register_buffer(
            "activity_scale",
            torch.tensor(target_normal["activity"]["scale"], dtype=torch.float32),
        )

    def loss(self, batch, future=None, objective="SUP", coefficient=0.0):
        safe_condition = torch.where(
            batch["condition_mask"][..., None], batch["condition"], 0
        ).detach()
        out = self(batch, safe_condition)
        group_weights = batch["group_weights"]
        weights = group_weights[:, 6]
        safe_target = torch.where(batch["target_mask"], batch["target"], 0)
        log_likelihood = -log_prob(
            safe_target, out["weights"], out["location"], out["scale"]
        )
        losses = []
        for j in range(3):
            mask = batch["target_mask"][:, j]
            losses.append(
                weighted_mean(log_likelihood[:, j], mask, group_weights[:, j])
            )
        marginal = torch.stack(losses).mean()
        conditional_mask = batch["target_mask"][:, 2] & batch["condition_mask"][:, 2]
        conditional_error = (
            (safe_target[:, 2] - out["conditional_location"][:, 2])
            / out["reference_scale"][:, 2]
        ).square()
        conditional = weighted_mean(
            conditional_error, conditional_mask, group_weights[:, 3]
        )
        safe_risk = torch.where(
            batch["risk_mask"], batch["log_risk"], batch["sigma_daily"].log()
        )
        risk_target = (
            safe_risk - batch["sigma_daily"].log() - self.risk_center
        ) / self.risk_scale
        risk_error = (out["risk_delta"] - risk_target).square()
        risk = weighted_mean(risk_error, batch["risk_mask"], group_weights[:, 4])
        safe_activity = torch.where(batch["activity_mask"], batch["activity"], 0)
        activity_target = (safe_activity - self.activity_center) / self.activity_scale
        activity_error = (out["activity"] - activity_target).square()
        activity = weighted_mean(
            activity_error, batch["activity_mask"], group_weights[:, 5]
        )
        observable = marginal + 0.25 * conditional + 0.125 * risk + 0.125 * activity
        auxiliary = out["state"].sum() * 0
        anchor_loss = auxiliary
        revision_loss = auxiliary
        target = None
        if future is not None:
            with torch.no_grad():
                self.teacher.eval()
                target_raw = self.teacher(future)
                target = (
                    target_raw - self.target_mean.detach().clone()
                ) / self.target_variance.detach().clone().clamp_min(1e-5).sqrt()
            if objective == "MARKET_JEPA":
                base = out["code"][:, 2]
                loading = self.market_loading(out["state"]).reshape(
                    -1, self.spec["width"], 6
                )
                explained = base + torch.einsum(
                    "bdu,bu->bd", loading, safe_condition[:, 2]
                )
                per = 0.25 * (base - target).square().mean(-1) + 0.75 * (
                    explained - target
                ).square().mean(-1)
                valid = batch["teacher_mask"] & batch["condition_mask"][:, 2]
                auxiliary = weighted_mean(per, valid, group_weights[:, 7])
            elif objective == "PRIOR_JEPA":
                a, r = out["anchor"][:, 2], out["revision"][:, 2]
                anchor_loss = weighted_mean(
                    (a - target).square().mean(-1), batch["teacher_mask"], weights
                )
                revision_loss = weighted_mean(
                    (r - (target - a).detach()).square().mean(-1),
                    batch["teacher_mask"],
                    weights,
                )
                auxiliary = anchor_loss + revision_loss
        if objective == "FIXED":
            predicted = self.fixed_head(out["code"][:, 2])
            mask = batch["fixed_mask"] & batch["teacher_mask"][:, None]
            fixed_values = torch.where(mask, batch["fixed"], self.fixed_center[None])
            fixed_target = (fixed_values - self.fixed_center) / self.fixed_scale
            value = (predicted - fixed_target).square()
            matrix_weights = weights[:, None] * mask
            auxiliary = (torch.where(mask, value, 0) * matrix_weights).sum() / max(
                value.numel(), 1
            )
        return observable + coefficient * auxiliary, {
            "observable": observable,
            "auxiliary": auxiliary,
            "anchor_auxiliary": anchor_loss,
            "revision_auxiliary": revision_loss,
            "marginal": marginal,
            "conditional": conditional,
            "risk": risk,
            "activity": activity,
            "target_raw": target_raw.detach() if target is not None else None,
            "output": out,
        }

    @torch.no_grad()
    def after_step(self, stats, batch, decay=0.995):
        for teacher, online in zip(
            self.teacher.parameters(), self.encoder.parameters(), strict=True
        ):
            teacher.lerp_(online, 1 - decay)
        target = stats.get("target_raw")
        if target is not None:
            mask = batch["teacher_mask"].to(target.dtype)
            count = mask.sum()
            mean = (target * mask[:, None]).sum(0) / count.clamp_min(1)
            variance = (
                ((target - mean).square().mean(-1)) * mask
            ).sum() / count.clamp_min(1)
            valid = (count > 0).to(target.dtype)
            self.target_mean.lerp_(mean, 0.05 * valid)
            self.target_variance.lerp_(variance.clamp_min(1e-5), 0.05 * valid)
            self.target_updates.add_(valid.to(torch.long))


def specification(
    config, metadata, *, backbone="attention", history=None, width=None, blocks=None
):
    return {
        "history": history or config["history"],
        "width": width or config["width"],
        "blocks": blocks or config["blocks"],
        "attention_heads": config["attention_heads"],
        "patch": config["patch"],
        "stock_width": len(metadata["stock_fields"]),
        "context_width": len(metadata["context_fields"]),
        "fact_width": len(metadata["fact_fields"]),
        "prior_width": 13,
        "backbone": backbone,
    }


def serving_state(model):
    return {
        k: value.detach().cpu()
        for k, value in model.state_dict().items()
        if not k.startswith("teacher.")
        and k
        not in (
            "target_mean",
            "target_variance",
            "target_updates",
            "fixed_center",
            "fixed_scale",
            "risk_center",
            "risk_scale",
            "activity_center",
            "activity_scale",
        )
    }


def to_device(batch, device):
    return {
        key: {k: v.to(device) for k, v in value.items()}
        if isinstance(value, dict)
        else value.to(device)
        for key, value in batch.items()
    }


def state_rank(values):
    values = np.asarray(values, float)
    eigen = np.linalg.eigvalsh(np.cov(values, rowvar=False)).clip(0)
    probability = eigen / max(eigen.sum(), 1e-12)
    return float(np.exp(-np.sum(probability * np.log(np.maximum(probability, 1e-12)))))
