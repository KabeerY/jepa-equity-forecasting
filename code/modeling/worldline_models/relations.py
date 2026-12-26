from __future__ import annotations

import torch
import torch.nn.functional as F

from worldline_models.graph import RelationEdges


def sector_relation(
    sector_ids: torch.Tensor,
    *,
    available: torch.Tensor | None = None,
) -> RelationEdges:
    """Directed within-sector edges for one point-in-time classification snapshot."""

    if sector_ids.ndim != 1:
        raise ValueError("sector_ids must have shape [nodes]")
    nodes = len(sector_ids)
    if available is None:
        available = torch.ones(nodes, dtype=torch.bool, device=sector_ids.device)
    if available.shape != (nodes,):
        raise ValueError("available must have shape [nodes]")
    sources: list[torch.Tensor] = []
    destinations: list[torch.Tensor] = []
    for sector in torch.unique(sector_ids[available]):
        members = torch.where(available & sector_ids.eq(sector))[0]
        if len(members) < 2:
            continue
        source = members.repeat_interleave(len(members))
        destination = members.repeat(len(members))
        keep = source.ne(destination)
        sources.append(source[keep])
        destinations.append(destination[keep])
    if not sources:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=sector_ids.device)
    else:
        edge_index = torch.stack([torch.cat(sources), torch.cat(destinations)])
    return RelationEdges(edge_index.long(), torch.ones(edge_index.shape[1]))


def _pairwise_complete_correlation(
    returns: torch.Tensor,
    observed: torch.Tensor,
    *,
    minimum_history: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    values = returns.double().masked_fill(~observed, 0.0)
    mask = observed.double()
    counts = mask.T @ mask
    safe_counts = counts.clamp_min(1.0)
    sums = values.T @ mask
    sums_squared = values.square().T @ mask
    cross = values.T @ values
    covariance = cross - sums * sums.T / safe_counts
    sum_squares_x = sums_squared - sums.square() / safe_counts
    sum_squares_y = sum_squares_x.T
    denominator = (sum_squares_x * sum_squares_y).clamp_min(0.0).sqrt()
    correlation = covariance / denominator.clamp_min(1e-12)
    valid = counts.ge(minimum_history) & denominator.gt(1e-12)
    correlation = torch.where(valid, correlation, torch.zeros_like(correlation))
    correlation.fill_diagonal_(0.0)
    return correlation.float(), counts


def _topk_relation(
    scores: torch.Tensor,
    *,
    topk: int,
    minimum_weight: float,
) -> RelationEdges:
    nodes = scores.shape[0]
    sources: list[torch.Tensor] = []
    destinations: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    for destination in range(nodes):
        column = scores[:, destination]
        count = min(topk, int(column.gt(minimum_weight).sum()))
        if count == 0:
            continue
        selected_weight, selected_source = torch.topk(column, count)
        sources.append(selected_source)
        destinations.append(torch.full_like(selected_source, destination))
        weights.append(selected_weight)
    if not sources:
        return RelationEdges(
            torch.empty((2, 0), dtype=torch.long, device=scores.device),
            torch.empty(0, dtype=scores.dtype, device=scores.device),
        )
    return RelationEdges(
        torch.stack([torch.cat(sources), torch.cat(destinations)]).long(),
        torch.cat(weights).clamp(0.0, 1.0),
    )


def trailing_correlation_relations(
    returns: torch.Tensor,
    observed: torch.Tensor,
    *,
    topk: int = 16,
    minimum_history: int = 40,
    minimum_absolute_correlation: float = 0.15,
) -> dict[str, RelationEdges]:
    """Separate positive and negative trailing-correlation channels without look-ahead."""

    if returns.ndim != 2 or observed.shape != returns.shape:
        raise ValueError("returns and observed must have shape [time, nodes]")
    if topk < 1 or minimum_history < 2:
        raise ValueError("topk and minimum_history must be positive")
    observed = observed.bool() & torch.isfinite(returns)
    correlation, _ = _pairwise_complete_correlation(
        returns,
        observed,
        minimum_history=minimum_history,
    )
    positive = torch.where(correlation > 0, correlation, torch.zeros_like(correlation))
    negative = torch.where(correlation < 0, -correlation, torch.zeros_like(correlation))
    return {
        "correlation_positive": _topk_relation(
            positive,
            topk=topk,
            minimum_weight=minimum_absolute_correlation,
        ),
        "correlation_negative": _topk_relation(
            negative,
            topk=topk,
            minimum_weight=minimum_absolute_correlation,
        ),
    }


def learned_similarity_relation(
    latents: torch.Tensor,
    *,
    available: torch.Tensor | None = None,
    topk: int = 8,
) -> RelationEdges:
    """Inspectable top-k latent similarity candidate, never described as a causal edge."""

    if latents.ndim != 2:
        raise ValueError("latents must have shape [nodes, latent]")
    nodes = len(latents)
    if available is None:
        available = torch.ones(nodes, dtype=torch.bool, device=latents.device)
    if available.shape != (nodes,):
        raise ValueError("available must have shape [nodes]")
    normalized = F.normalize(latents, dim=-1)
    similarity = normalized @ normalized.T
    similarity.fill_diagonal_(-1.0)
    valid_pair = available[:, None] & available[None, :]
    similarity = torch.where(valid_pair, similarity, torch.full_like(similarity, -1.0))
    confidence = ((similarity + 1.0) / 2.0).clamp(0.0, 1.0)
    confidence = torch.where(valid_pair, confidence, torch.zeros_like(confidence))
    confidence.fill_diagonal_(0.0)
    return _topk_relation(confidence, topk=topk, minimum_weight=0.0)
