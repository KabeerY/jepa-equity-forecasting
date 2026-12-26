from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

_RELATION_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


@dataclass(frozen=True, slots=True)
class RelationEdges:
    """One point-in-time relation channel shared by a cross-sectional batch.

    Edge weights are non-negative confidence/exposure magnitudes. Signed relations should be
    represented as separate channels (for example ``correlation_positive`` and
    ``correlation_negative``) so a negative sign is never confused with missing confidence.
    """

    edge_index: torch.Tensor
    edge_weight: torch.Tensor

    def validate(self, *, nodes: int, batch: int) -> None:
        if self.edge_index.dtype != torch.long or self.edge_index.ndim != 2:
            raise TypeError("edge_index must be a long tensor with shape [2, edges]")
        if self.edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, edges]")
        edges = self.edge_index.shape[1]
        if self.edge_weight.shape not in {(edges,), (batch, edges)}:
            raise ValueError("edge_weight must have shape [edges] or [batch, edges]")
        if edges and (self.edge_index.min() < 0 or self.edge_index.max() >= nodes):
            raise IndexError("edge_index contains a node outside the current panel")
        if not torch.isfinite(self.edge_weight).all():
            raise FloatingPointError("edge_weight contains a non-finite value")
        if (self.edge_weight < 0).any():
            raise ValueError("edge weights must be non-negative; split signed relations")


@dataclass(slots=True)
class GraphEncoderState:
    latent: torch.Tensor
    relation_gates: torch.Tensor
    edge_attention: dict[str, torch.Tensor]


def _incoming_softmax(
    scores: torch.Tensor,
    destinations: torch.Tensor,
    active: torch.Tensor,
    nodes: int,
) -> torch.Tensor:
    """Softmax over incoming edges without torch-scatter or PyG."""

    batch_heads, edges = scores.shape
    if edges == 0:
        return scores
    destination_index = destinations.view(1, -1).expand(batch_heads, -1)
    safe_scores = torch.where(active, scores, torch.full_like(scores, -torch.inf))
    maxima = torch.full(
        (batch_heads, nodes),
        -torch.inf,
        dtype=scores.dtype,
        device=scores.device,
    )
    maxima.scatter_reduce_(1, destination_index, safe_scores, reduce="amax", include_self=True)
    gathered_maxima = maxima.gather(1, destination_index)
    stabilized = torch.where(active, scores - gathered_maxima, torch.zeros_like(scores))
    numerators = stabilized.clamp(-60.0, 60.0).exp() * active.to(scores.dtype)
    denominators = torch.zeros((batch_heads, nodes), dtype=scores.dtype, device=scores.device)
    denominators.scatter_add_(1, destination_index, numerators)
    return numerators / denominators.gather(1, destination_index).clamp_min(1e-12)


class TypedGraphAttentionLayer(nn.Module):
    """Width-safe attention over declared, inspectable relation channels."""

    def __init__(
        self,
        latent_dim: int,
        relation_names: tuple[str, ...],
        *,
        heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if latent_dim % heads:
            raise ValueError("latent_dim must be divisible by heads")
        if not relation_names or len(set(relation_names)) != len(relation_names):
            raise ValueError("relation_names must be non-empty and unique")
        if any(not _RELATION_NAME.fullmatch(name) for name in relation_names):
            raise ValueError("relation names must be identifier-safe")
        self.latent_dim = latent_dim
        self.heads = heads
        self.head_dim = latent_dim // heads
        self.relation_names = relation_names
        self.query = nn.ModuleDict(
            {name: nn.Linear(latent_dim, latent_dim, bias=False) for name in relation_names}
        )
        self.key = nn.ModuleDict(
            {name: nn.Linear(latent_dim, latent_dim, bias=False) for name in relation_names}
        )
        self.value = nn.ModuleDict(
            {name: nn.Linear(latent_dim, latent_dim, bias=False) for name in relation_names}
        )
        self.output = nn.ModuleDict(
            {name: nn.Linear(latent_dim, latent_dim, bias=False) for name in relation_names}
        )
        self.edge_bias = nn.Parameter(torch.zeros(len(relation_names), heads))
        self.relation_logits = nn.Parameter(torch.zeros(len(relation_names)))
        self.dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(latent_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 4, latent_dim),
        )
        self.output_norm = nn.LayerNorm(latent_dim)

    def _relation_message(
        self,
        states: torch.Tensor,
        node_mask: torch.Tensor,
        source_mask: torch.Tensor,
        edges: RelationEdges,
        relation: str,
        relation_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, nodes, _ = states.shape
        edges.validate(nodes=nodes, batch=batch)
        edge_index = edges.edge_index.to(states.device)
        source, destination = edge_index[0], edge_index[1]
        edge_count = edge_index.shape[1]
        if edge_count == 0:
            empty_attention = states.new_zeros((batch, 0, self.heads))
            return torch.zeros_like(states), empty_attention
        weights = edges.edge_weight.to(device=states.device, dtype=states.dtype)
        if weights.ndim == 1:
            weights = weights.unsqueeze(0).expand(batch, -1)
        active = source_mask[:, source] & node_mask[:, destination] & weights.gt(0)

        def heads(projected: torch.Tensor) -> torch.Tensor:
            return projected.view(batch, nodes, self.heads, self.head_dim)

        queries = heads(self.query[relation](states))[:, destination]
        keys = heads(self.key[relation](states))[:, source]
        values = heads(self.value[relation](states))[:, source]
        scores = (queries * keys).sum(dim=-1) / math.sqrt(self.head_dim)
        scores = scores + self.edge_bias[relation_index].view(1, 1, -1) * weights.unsqueeze(-1)
        flat_scores = scores.permute(0, 2, 1).reshape(batch * self.heads, edge_count)
        flat_active = (
            active.unsqueeze(1)
            .expand(batch, self.heads, edge_count)
            .reshape(batch * self.heads, edge_count)
        )
        attention = _incoming_softmax(flat_scores, destination, flat_active, nodes)
        attention = attention.view(batch, self.heads, edge_count).permute(0, 2, 1)
        messages = values * attention.unsqueeze(-1) * weights.unsqueeze(-1).unsqueeze(-1)
        aggregated = states.new_zeros((batch, nodes, self.heads, self.head_dim))
        destination_index = destination.view(1, -1, 1, 1).expand_as(messages)
        aggregated.scatter_add_(1, destination_index, messages)
        output = self.output[relation](aggregated.reshape(batch, nodes, self.latent_dim))
        return output, attention

    def forward(
        self,
        states: torch.Tensor,
        relations: Mapping[str, RelationEdges],
        node_mask: torch.Tensor | None = None,
        source_mask: torch.Tensor | None = None,
    ) -> GraphEncoderState:
        if states.ndim != 3:
            raise ValueError("states must have shape [batch, nodes, latent]")
        batch, nodes, latent = states.shape
        if latent != self.latent_dim:
            raise ValueError(f"expected latent width {self.latent_dim}, received {latent}")
        unknown = set(relations) - set(self.relation_names)
        if unknown:
            raise KeyError(f"undeclared relation channels: {sorted(unknown)}")
        if node_mask is None:
            node_mask = torch.ones((batch, nodes), dtype=torch.bool, device=states.device)
        if node_mask.shape != (batch, nodes):
            raise ValueError("node_mask must have shape [batch, nodes]")
        node_mask = node_mask.to(device=states.device, dtype=torch.bool)
        if source_mask is None:
            source_mask = node_mask
        if source_mask.shape != (batch, nodes):
            raise ValueError("source_mask must have shape [batch, nodes]")
        source_mask = source_mask.to(device=states.device, dtype=torch.bool)
        messages: list[torch.Tensor] = []
        attention: dict[str, torch.Tensor] = {}
        for relation_index, name in enumerate(self.relation_names):
            relation_edges = relations.get(name)
            if relation_edges is None:
                message = torch.zeros_like(states)
                edge_attention = states.new_zeros((batch, 0, self.heads))
            else:
                message, edge_attention = self._relation_message(
                    states, node_mask, source_mask, relation_edges, name, relation_index
                )
            messages.append(message)
            attention[name] = edge_attention
        gates = torch.softmax(self.relation_logits, dim=0)
        mixed = sum(gate * message for gate, message in zip(gates, messages, strict=True))
        hidden = self.attention_norm(states + self.dropout(mixed))
        hidden = self.output_norm(hidden + self.dropout(self.feed_forward(hidden)))
        hidden = hidden * node_mask.unsqueeze(-1)
        return GraphEncoderState(hidden, gates, attention)


class DynamicGraphEncoder(nn.Module):
    """Module 3 stack; graph construction remains an upstream point-in-time contract."""

    def __init__(
        self,
        latent_dim: int,
        relation_names: tuple[str, ...],
        *,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                TypedGraphAttentionLayer(
                    latent_dim,
                    relation_names,
                    heads=heads,
                    dropout=dropout,
                )
                for _ in range(layers)
            ]
        )

    def forward(
        self,
        states: torch.Tensor,
        relations: Mapping[str, RelationEdges],
        node_mask: torch.Tensor | None = None,
        source_mask: torch.Tensor | None = None,
    ) -> GraphEncoderState:
        latest: GraphEncoderState | None = None
        for layer in self.layers:
            latest = layer(states, relations, node_mask, source_mask)
            states = latest.latent
        if latest is None:
            raise RuntimeError("DynamicGraphEncoder requires at least one layer")
        return latest
