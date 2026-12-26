from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from worldline_models.models import FeatureTokenEncoder, StockJEPA


class MomentumTargetEncoder(nn.Module):
    """Module 5 encoder for actual post-event stock states.

    It begins as an exact copy of the selected Module 1 stock encoder. During any joint
    fine-tuning it may follow the online encoder by a fixed EMA; it never receives gradients.
    """

    def __init__(self, online_encoder: FeatureTokenEncoder, *, ema_decay: float = 0.996) -> None:
        super().__init__()
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1)")
        self.encoder = deepcopy(online_encoder).requires_grad_(False)
        self.encoder.eval()
        self.ema_decay = ema_decay

    @classmethod
    def from_stock_jepa(
        cls, model: StockJEPA, *, ema_decay: float | None = None
    ) -> MomentumTargetEncoder:
        return cls(
            model.online_encoder,
            ema_decay=model.ema_decay if ema_decay is None else ema_decay,
        )

    @torch.no_grad()
    def update_from(
        self,
        online_encoder: FeatureTokenEncoder,
        *,
        decay: float | None = None,
    ) -> None:
        rate = self.ema_decay if decay is None else decay
        if not 0.0 <= rate < 1.0:
            raise ValueError("EMA decay must be in [0, 1)")
        online_parameters = dict(online_encoder.named_parameters())
        for name, target in self.encoder.named_parameters():
            source = online_parameters[name]
            target.data.mul_(rate).add_(source.data, alpha=1.0 - rate)
        online_buffers = dict(online_encoder.named_buffers())
        for name, target in self.encoder.named_buffers():
            source = online_buffers[name]
            if torch.is_floating_point(target):
                target.data.mul_(rate).add_(source.data, alpha=1.0 - rate)
            else:
                target.data.copy_(source.data)

    @torch.no_grad()
    def forward(self, values: torch.Tensor, natural_missing: torch.Tensor) -> torch.Tensor:
        if values.shape != natural_missing.shape or values.ndim != 4:
            raise ValueError(
                "post-event values and missingness must have shape "
                "[batch, horizon, nodes, features]"
            )
        batch, horizon, nodes, features = values.shape
        flattened_values = values.reshape(batch * horizon * nodes, features)
        flattened_missing = natural_missing.reshape(batch * horizon * nodes, features).bool()
        state = self.encoder(
            flattened_values,
            flattened_missing,
            torch.zeros_like(flattened_missing),
        )
        return state.latent.view(batch, horizon, nodes, -1)

    def train(self, mode: bool = True) -> MomentumTargetEncoder:
        super().train(False)
        self.encoder.eval()
        return self
