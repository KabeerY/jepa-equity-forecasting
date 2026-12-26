from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(slots=True)
class LatentForecast:
    mean: torch.Tensor
    log_scale: torch.Tensor

    @property
    def scale(self) -> torch.Tensor:
        return self.log_scale.exp()

    def loss(
        self,
        target: torch.Tensor,
        target_mask: torch.Tensor | None = None,
        *,
        cosine_weight: float = 0.1,
    ) -> torch.Tensor:
        if target.shape != self.mean.shape:
            raise ValueError("target and forecast mean must have the same shape")
        if self.log_scale.shape != self.mean.shape:
            raise ValueError("forecast mean and log_scale must have the same shape")
        standardized = (target - self.mean) / self.scale
        gaussian_nll = 0.5 * standardized.square() + self.log_scale
        per_target = gaussian_nll.mean(dim=-1)
        cosine = 1.0 - F.cosine_similarity(self.mean, target, dim=-1)
        per_target = per_target + cosine_weight * cosine
        if target_mask is None:
            return per_target.mean()
        if target_mask.shape != per_target.shape:
            raise ValueError("target_mask must have shape [batch, horizon, nodes]")
        valid = target_mask.bool()
        if not valid.any():
            raise ValueError("target_mask has no observed targets")
        return per_target[valid].mean()


def _apply_film(
    states: torch.Tensor,
    gamma: torch.Tensor | None,
    beta: torch.Tensor | None,
) -> torch.Tensor:
    if gamma is None and beta is None:
        return states
    if gamma is None or beta is None or gamma.shape != beta.shape:
        raise ValueError("gamma and beta must be supplied together with matching shapes")
    if gamma.ndim == 3:
        gamma = gamma.unsqueeze(2)
        beta = beta.unsqueeze(2)
    if gamma.ndim != 4 or gamma.shape[:2] != states.shape[:2]:
        raise ValueError(
            "FiLM tensors must be [batch, time, latent] or [batch, time, nodes, latent]"
        )
    if gamma.shape[-1] != states.shape[-1] or gamma.shape[2] not in {1, states.shape[2]}:
        raise ValueError("FiLM tensor dimensions do not match the latent sequence")
    return gamma * states + beta


class DualTimescaleLatentPredictor(nn.Module):
    """Module 4 baseline contract with causal fast and slow recurrent branches.

    The interface is deliberately backbone-neutral. A Mamba-3 implementation can replace either
    recurrent branch after its Linux/CUDA probe without changing graph, target, or mismatch code.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        *,
        horizons: int = 5,
        slow_stride: int = 5,
        layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if horizons < 1 or slow_stride < 1:
            raise ValueError("horizons and slow_stride must be positive")
        self.latent_dim = latent_dim
        self.horizons = horizons
        self.slow_stride = slow_stride
        recurrent_dropout = dropout if layers > 1 else 0.0
        self.input_projection = nn.Sequential(
            nn.Linear(latent_dim + 1, latent_dim),
            nn.GELU(),
            nn.LayerNorm(latent_dim),
        )
        self.fast_branch = nn.GRU(
            latent_dim,
            latent_dim,
            num_layers=layers,
            dropout=recurrent_dropout,
            batch_first=True,
        )
        self.slow_branch = nn.GRU(
            latent_dim + 1,
            latent_dim,
            num_layers=layers,
            dropout=recurrent_dropout,
            batch_first=True,
        )
        self.fusion_gate = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.Sigmoid(),
        )
        self.horizon_embedding = nn.Embedding(horizons, latent_dim)
        self.forecast_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.GELU(),
            nn.LayerNorm(latent_dim * 2),
            nn.Linear(latent_dim * 2, latent_dim * 2),
        )

    def _slow_sequence(
        self, states: torch.Tensor, observed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_nodes, time, latent = states.shape
        padding = (-time) % self.slow_stride
        if padding:
            states = F.pad(states, (0, 0, 0, padding))
            observed = F.pad(observed, (0, padding))
        groups = states.shape[1] // self.slow_stride
        grouped_states = states.view(batch_nodes, groups, self.slow_stride, latent)
        grouped_observed = observed.view(batch_nodes, groups, self.slow_stride)
        counts = grouped_observed.sum(dim=2, keepdim=True)
        pooled = (grouped_states * grouped_observed.unsqueeze(-1).to(states.dtype)).sum(
            dim=2
        ) / counts.clamp_min(1).to(states.dtype)
        available = counts.gt(0).to(states.dtype)
        return torch.cat([pooled, available], dim=-1), available.squeeze(-1).bool()

    def forward(
        self,
        states: torch.Tensor,
        node_observed: torch.Tensor,
        *,
        gamma: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
        event_gamma: torch.Tensor | None = None,
        event_beta: torch.Tensor | None = None,
    ) -> LatentForecast:
        if states.ndim != 4:
            raise ValueError("states must have shape [batch, time, nodes, latent]")
        batch, time, nodes, latent = states.shape
        if latent != self.latent_dim:
            raise ValueError(f"expected latent width {self.latent_dim}, received {latent}")
        if node_observed.shape != (batch, time, nodes):
            raise ValueError("node_observed must have shape [batch, time, nodes]")
        observed = node_observed.to(device=states.device, dtype=torch.bool)
        states = _apply_film(states, gamma, beta)
        states = states.masked_fill(~observed.unsqueeze(-1), 0.0)
        flattened = states.permute(0, 2, 1, 3).reshape(batch * nodes, time, latent)
        flat_observed = observed.permute(0, 2, 1).reshape(batch * nodes, time)
        fast_inputs = self.input_projection(
            torch.cat([flattened, flat_observed.unsqueeze(-1).to(states.dtype)], dim=-1)
        )
        _, fast_hidden = self.fast_branch(fast_inputs)
        slow_inputs, _ = self._slow_sequence(flattened, flat_observed)
        _, slow_hidden = self.slow_branch(slow_inputs)
        fast_state = fast_hidden[-1]
        slow_state = slow_hidden[-1]
        gate = self.fusion_gate(torch.cat([fast_state, slow_state], dim=-1))
        fused = gate * fast_state + (1.0 - gate) * slow_state
        if event_gamma is not None or event_beta is not None:
            if event_gamma is None or event_beta is None or event_gamma.shape != event_beta.shape:
                raise ValueError("event_gamma and event_beta must be supplied together")
            if event_gamma.shape != (batch, latent):
                raise ValueError("event FiLM tensors must have shape [batch, latent]")
            expanded_gamma = event_gamma.unsqueeze(1).expand(batch, nodes, latent)
            expanded_beta = event_beta.unsqueeze(1).expand(batch, nodes, latent)
            fused = expanded_gamma.reshape(batch * nodes, latent) * fused + expanded_beta.reshape(
                batch * nodes, latent
            )
        horizons = self.horizon_embedding.weight.unsqueeze(0)
        forecast_parameters = self.forecast_head(fused.unsqueeze(1) + horizons)
        mean, log_scale = forecast_parameters.chunk(2, dim=-1)
        mean = mean.view(batch, nodes, self.horizons, latent).permute(0, 2, 1, 3)
        log_scale = (
            log_scale.clamp(-7.0, 3.0).view(batch, nodes, self.horizons, latent).permute(0, 2, 1, 3)
        )
        ever_observed = observed.any(dim=1).unsqueeze(1).unsqueeze(-1)
        mean = mean * ever_observed
        return LatentForecast(mean=mean, log_scale=log_scale)
