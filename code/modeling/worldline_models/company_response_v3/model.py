"""Shared temporal company/market state and conservative conditional response law."""

from __future__ import annotations

import copy

import torch
from torch import nn


class Tower(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.project = nn.Linear(6 * channels * 3, 64)
        self.position = nn.Parameter(torch.zeros(1, 21, 64))
        layer = nn.TransformerEncoderLayer(
            64, 4, 128, dropout=0, activation="gelu", batch_first=True, norm_first=True
        )
        self.temporal = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(64)

    def forward(self, value, observed, age):
        mask = observed.bool() & torch.isfinite(value)
        joined = torch.cat(
            [torch.where(mask, value, 0), mask.to(value.dtype), age.clamp(0, 252) / 252], -1
        )
        h = self.project(joined.reshape(-1, 21, joined.shape[-1] * 6)) + self.position
        causal = torch.ones(21, 21, device=h.device, dtype=torch.bool).triu(1)
        return self.norm(self.temporal(h, mask=causal)[:, -1])


class PacketEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(200, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.direction = nn.Sequential(nn.Linear(67, 32), nn.GELU(), nn.Linear(32, 4))
        self.behavior = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 5))

    def forward(self, packet, mask, query):
        r, f = packet[..., :1], packet[..., 1:]
        features = torch.cat(
            [packet, r * f, r.square(), r.clamp_max(0).square(), mask[..., None].to(r.dtype)], -1
        )
        features = torch.where(mask[..., None], features, 0).clamp(-20, 20)
        z = self.encoder(features.flatten(-2))
        zq = z[..., None, :].expand(*query.shape[:-1], 64)
        return self.direction(torch.cat([zq, query], -1)), self.behavior(z)


class CompanyModel(nn.Module):
    def __init__(self, stats, arm="K", peers=False):
        super().__init__()
        if arm not in ("D", "K", "FIXED", "EMA", "MULTI"):
            raise ValueError("Unknown v3 arm")
        self.arm, self.peers = arm, peers
        for name in (
            "stock_center",
            "stock_scale",
            "market_center",
            "market_scale",
            "facts_center",
            "facts_scale",
            "factor_center",
            "factor_scale",
            "beta_correction_scale",
        ):
            self.register_buffer(name, torch.tensor(stats[name], dtype=torch.float32))
        self.register_buffer("return_unit", torch.tensor(stats["return_unit"], dtype=torch.float32))
        self.stock_tower, self.market_tower = Tower(8), Tower(6)
        self.filing = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 16))
        self.company_fuse = nn.Linear(80, 64)
        self.peer_map = nn.Sequential(nn.Linear(4, 16), nn.GELU())
        self.fuse = nn.Sequential(nn.Linear(145, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU())
        self.response = nn.Linear(128, 4)
        self.direct = nn.Linear(128, 40)
        self.direction_predictor = nn.Sequential(nn.Linear(131, 64), nn.GELU(), nn.Linear(64, 4))
        self.behavior_predictor = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 5))
        self.packet = PacketEncoder()
        self.teacher = copy.deepcopy(self.packet)
        self.teacher.requires_grad_(False)
        self.direction_decoder = nn.Linear(4, 1)
        self.behavior_decoder = nn.Linear(5, 5)
        self.register_buffer("behavior_center", torch.zeros(5))
        self.register_buffer("behavior_scale", torch.ones(5))
        self.register_buffer("code_direction_center", torch.zeros(4))
        self.register_buffer("code_direction_scale", torch.ones(4))
        self.register_buffer("code_behavior_center", torch.zeros(5))
        self.register_buffer("code_behavior_scale", torch.ones(5))
        self.register_buffer("fixed_behavior_rotation", torch.eye(5))
        # All arms initially reproduce the same observable response/risk baseline.
        nn.init.zeros_(self.response.weight)
        nn.init.zeros_(self.response.bias)
        nn.init.zeros_(self.direct.weight)
        nn.init.zeros_(self.direct.bias)

    def history_parameters(self):
        excluded = ("packet.", "teacher.", "direction_decoder.", "behavior_decoder.")
        return [
            p
            for name, p in self.named_parameters()
            if p.requires_grad and not name.startswith(excluded)
        ]

    def packet_parameters(self):
        return (
            list(self.packet.parameters())
            + list(self.direction_decoder.parameters())
            + list(self.behavior_decoder.parameters())
        )

    def encode(self, history):
        x = ((history["stock"] - self.stock_center) / self.stock_scale).clamp(-10, 10)
        c = ((history["market"] - self.market_center) / self.market_scale).clamp(-10, 10)
        b, n = x.shape[:2]
        z = self.stock_tower(x, history["stock_observed"], history["stock_age"]).reshape(b, n, 64)
        market = self.market_tower(c, history["market_observed"], history["market_age"])
        fm = history["facts_observed"].bool()
        facts = torch.where(
            fm, ((history["facts"] - self.facts_center) / self.facts_scale).clamp(-10, 10), 0
        )
        filing = self.filing(
            torch.cat([facts, fm.to(x.dtype), history["facts_age"].clamp(0, 999) / 460], -1)
        )
        z = self.company_fuse(torch.cat([z, filing], -1))
        z = z * history["present"][..., None]
        pool = torch.zeros(b, n, 16, device=x.device, dtype=x.dtype)
        if self.peers:
            rawr = history["stock"][..., 0]
            beta = history["stock"][..., 4:7]
            fac = history["market"][:, None, :, :3] - self.factor_center
            residual = rawr[..., 1:] - (beta[..., :-1, :] * fac[..., 1:, :]).sum(-1)
            valid = history["stock_observed"][..., 1:, 0].bool() & history["stock_observed"][
                ..., :-1, 4:7
            ].all(-1)
            valid &= history["market_observed"][:, None, 1:, :3].all(-1)
            recent, vm = residual[..., -20:], valid[..., -20:]
            count = vm.sum(-1).clamp_min(1)
            mean = torch.where(vm, recent, 0).sum(-1) / count
            variance = torch.where(vm, recent.square(), 0).sum(-1) / count
            summary = torch.stack(
                [
                    mean / self.return_unit,
                    variance.sqrt() / self.return_unit,
                    count / 20,
                    (vm.sum(-1) > 0).to(x.dtype),
                ],
                -1,
            )
            permitted = history["present"].bool() & history["fit_assets"].bool()
            # Dated cohorts select one security per issuer; broader callers supply groups.
            if "issuer_group" in history:
                same = history["issuer_group"][:, :, None] == history["issuer_group"][:, None, :]
            else:
                same = torch.eye(n, device=x.device, dtype=torch.bool)[None]
            eligible = permitted[:, None, :] & ~same
            # Exclude before summation so excluded magnitudes cannot affect rounding.
            numerator = torch.einsum("bij,bjf->bif", eligible.to(summary.dtype), summary)
            denominator = eligible.sum(-1)
            pool = (
                self.peer_map(numerator / denominator.clamp_min(1)[..., None])
                * (denominator > 0)[..., None]
            )
        lead = history["lead"].reshape(b, 1, 1).expand(b, n, 1)
        hidden = self.fuse(torch.cat([z, market[:, None].expand(-1, n, -1), pool, lead], -1))
        output = self.response(hidden)
        beta = history["beta"] + 2 * self.beta_correction_scale * torch.tanh(output[..., :3])
        scale = history["scale"].clamp_min(1e-4) * torch.exp(
            torch.log(torch.tensor(2.0, device=x.device)) * torch.tanh(output[..., 3])
        )
        direct = self.direct(hidden)
        return {
            "hidden": hidden,
            "beta": beta,
            "scale": scale,
            "direct_mean": 0.25 * self.return_unit * torch.tanh(direct[..., :20]),
            "direct_scale": history["scale"].clamp_min(1e-4)[..., None]
            * torch.exp(
                torch.log(torch.tensor(2.0, device=x.device)) * torch.tanh(direct[..., 20:])
            ),
        }

    def codes(self, state, queries):
        z = state["hidden"][..., None, :].expand(*queries.shape[:-1], 128)
        return self.direction_predictor(torch.cat([z, queries], -1)), self.behavior_predictor(
            state["hidden"]
        )

    def paths(self, state, factors, residual, lead=0, conditional=False):
        if self.arm == "D" and not conditional:
            noise = residual[..., lead : lead + 20]
            daily = state["direct_mean"][:, None] + state["direct_scale"][:, None] * noise
        else:
            # Equivalent target packets use the same contraction shape and layout.
            offset = 0 if conditional else lead
            target_factors = factors[..., offset : offset + 20, :].contiguous()
            noise = residual[..., offset : offset + 20].contiguous()
            centered = target_factors - self.factor_center
            daily = (
                torch.einsum("bshf,bnf->bsnh", centered, state["beta"])
                + state["scale"][:, None, :, None] * noise
            )
        if daily.shape[-1] != 20:
            raise ValueError("Response law requires exactly 20 target days")
        return daily.clamp_min(-1)

    @torch.no_grad()
    def update_teacher(self):
        for target, source in zip(self.teacher.parameters(), self.packet.parameters(), strict=True):
            target.lerp_(source, 0.005)
