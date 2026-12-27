from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from worldline_models.dynamics import DualTimescaleLatentPredictor, LatentForecast
from worldline_models.graph import DynamicGraphEncoder, RelationEdges
from worldline_models.models import ContextJEPA, StockJEPA
from worldline_models.target import MomentumTargetEncoder


@dataclass(slots=True)
class ExpectedObservedState:
    forecast: LatentForecast
    observed_latent: torch.Tensor
    residual: torch.Tensor
    prediction_loss: torch.Tensor
    context_latent: torch.Tensor
    event_context_latent: torch.Tensor
    graph_latent: torch.Tensor


class ExpectedObservedWorldModel(nn.Module):
    """Shape-safe bridge from Modules 1/2 through Modules 3/4/5.

    The model produces a conditional latent forecast and a separately encoded observed state.
    Calibration and persistence remain Module 6 post-fit operations on cross-fitted residuals.
    """

    def __init__(
        self,
        stock_model: StockJEPA,
        context_model: ContextJEPA,
        graph_encoder: DynamicGraphEncoder,
        dynamics: DualTimescaleLatentPredictor,
        *,
        target_ema_decay: float = 0.996,
        freeze_representation_encoders: bool = True,
    ) -> None:
        super().__init__()
        self.stock_model = stock_model
        self.context_model = context_model
        self.graph_encoder = graph_encoder
        self.dynamics = dynamics
        self.target_encoder = MomentumTargetEncoder(
            stock_model.online_encoder,
            ema_decay=target_ema_decay,
        )
        latent_dim = stock_model.online_encoder.latent_head.out_features
        self.object_mask_token = nn.Parameter(torch.randn(latent_dim) * 0.02)
        self.freeze_representation_encoders = freeze_representation_encoders
        if freeze_representation_encoders:
            self.stock_model.requires_grad_(False).eval()
            self.context_model.requires_grad_(False).eval()

    def train(self, mode: bool = True) -> ExpectedObservedWorldModel:
        super().train(mode)
        self.target_encoder.eval()
        if self.freeze_representation_encoders:
            self.stock_model.eval()
            self.context_model.eval()
        return self

    def forward(
        self,
        pre_stock_values: torch.Tensor,
        pre_stock_missing: torch.Tensor,
        context_values: torch.Tensor,
        context_missing: torch.Tensor,
        event_context_values: torch.Tensor,
        event_context_missing: torch.Tensor,
        relations_by_time: Sequence[Mapping[str, RelationEdges]],
        post_stock_values: torch.Tensor,
        post_stock_missing: torch.Tensor,
        *,
        pre_node_observed: torch.Tensor,
        post_node_observed: torch.Tensor,
        object_mask: torch.Tensor | None = None,
    ) -> ExpectedObservedState:
        if pre_stock_values.ndim != 4 or pre_stock_values.shape != pre_stock_missing.shape:
            raise ValueError("pre-stock tensors must be [batch, time, nodes, features]")
        batch, time, nodes, stock_features = pre_stock_values.shape
        if context_values.ndim != 3 or context_values.shape != context_missing.shape:
            raise ValueError("context tensors must be [batch, time, features]")
        if context_values.shape[:2] != (batch, time):
            raise ValueError("stock and context histories must share batch and time")
        if (
            event_context_values.ndim != 2
            or event_context_values.shape != event_context_missing.shape
            or event_context_values.shape != (batch, context_values.shape[-1])
        ):
            raise ValueError("event context tensors must have shape [batch, context features]")
        if pre_node_observed.shape != (batch, time, nodes):
            raise ValueError("pre_node_observed must have shape [batch, time, nodes]")
        if len(relations_by_time) != time:
            raise ValueError("relations_by_time must contain one point-in-time graph per session")
        if post_stock_values.shape != post_stock_missing.shape or post_stock_values.ndim != 4:
            raise ValueError("post-stock tensors must be [batch, horizon, nodes, features]")
        if post_stock_values.shape[0] != batch or post_stock_values.shape[2] != nodes:
            raise ValueError("pre- and post-event panels must share batch and nodes")
        if post_stock_values.shape[3] != stock_features:
            raise ValueError("pre- and post-event panels must share stock feature width")
        horizon = post_stock_values.shape[1]
        if horizon != self.dynamics.horizons:
            raise ValueError("post-event horizon does not match Module 4")
        if post_node_observed.shape != (batch, horizon, nodes):
            raise ValueError("post_node_observed must have shape [batch, horizon, nodes]")
        if object_mask is None:
            object_mask = torch.zeros(
                (batch, nodes), dtype=torch.bool, device=pre_stock_values.device
            )
        if object_mask.shape != (batch, nodes):
            raise ValueError("object_mask must have shape [batch, nodes]")
        object_mask = object_mask.bool()

        stock_state = self.stock_model.encode(
            pre_stock_values.reshape(batch * time * nodes, stock_features),
            pre_stock_missing.reshape(batch * time * nodes, stock_features).bool(),
        ).view(batch, time, nodes, -1)
        context_latent, gamma, beta = self.context_model.encode(
            context_values.reshape(batch * time, -1),
            context_missing.reshape(batch * time, -1).bool(),
        )
        context_latent = context_latent.view(batch, time, -1)
        gamma = gamma.view(batch, time, -1)
        beta = beta.view(batch, time, -1)
        event_context_latent, event_gamma, event_beta = self.context_model.encode(
            event_context_values,
            event_context_missing.bool(),
        )

        natural_nodes = pre_node_observed.bool()
        hidden_objects = object_mask.unsqueeze(1).expand(-1, time, -1)
        source_nodes = natural_nodes & ~hidden_objects
        mask_token = self.object_mask_token.view(1, 1, 1, -1)
        stock_state = torch.where(hidden_objects.unsqueeze(-1), mask_token, stock_state)
        graph_states: list[torch.Tensor] = []
        for time_index, relations in enumerate(relations_by_time):
            graph_state = self.graph_encoder(
                stock_state[:, time_index],
                relations,
                node_mask=natural_nodes[:, time_index],
                source_mask=source_nodes[:, time_index],
            )
            graph_states.append(graph_state.latent)
        graph_latent = torch.stack(graph_states, dim=1)
        forecast = self.dynamics(
            graph_latent,
            natural_nodes,
            gamma=gamma,
            beta=beta,
            event_gamma=event_gamma,
            event_beta=event_beta,
        )
        observed_latent = self.target_encoder(post_stock_values, post_stock_missing.bool())
        target_mask = post_node_observed.bool()
        if object_mask.any():
            target_mask &= object_mask.unsqueeze(1)
        prediction_loss = forecast.loss(observed_latent, target_mask)
        residual = observed_latent - forecast.mean
        return ExpectedObservedState(
            forecast=forecast,
            observed_latent=observed_latent,
            residual=residual,
            prediction_loss=prediction_loss,
            context_latent=context_latent,
            event_context_latent=event_context_latent,
            graph_latent=graph_latent,
        )
