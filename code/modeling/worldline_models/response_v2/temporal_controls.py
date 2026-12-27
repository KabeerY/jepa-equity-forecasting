"""Prespecified direct controls: random frozen state, compact GRU and no-paired head."""

from __future__ import annotations

import torch
from torch import nn

from .system import ForecastSystem

KINDS = ("D0_PLAIN", "D0_RANDOM", "D0_GRU")


class GRUTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(36, 64, num_layers=2, batch_first=True, dropout=0)
        self.norm = nn.LayerNorm(64)

    def forward(self, values, mask, age):
        if values.shape[-2:] != (126, 12):
            raise ValueError("GRU control needs the same 126 x 12 history")
        observed = mask.bool() & torch.isfinite(values)
        clean = torch.where(observed, values, 0)
        inputs = torch.cat(
            [clean, observed.to(clean.dtype), torch.where(observed, age, 0).clamp(0, 252) / 252], -1
        )
        flat = inputs.reshape(-1, 126, 36)
        result, _ = self.gru(flat)
        valid = observed.reshape(-1, 126 * 12).any(-1)
        return self.norm(result[:, -1]) * valid[:, None]


class DirectControl(ForecastSystem):
    def __init__(self, transforms, kind: str):
        if kind not in KINDS:
            raise ValueError("Unknown temporal/direct control")
        super().__init__(transforms, "D0")
        self.control_kind = kind
        if kind == "D0_RANDOM":
            for module in (self.core.asset, self.core.market, self.core.fuse, self.core.value_map):
                module.requires_grad_(False)
        elif kind == "D0_GRU":
            # Replace only the towers; common head initialization is retained.
            self.core.asset, self.core.market = GRUTower(), GRUTower()
