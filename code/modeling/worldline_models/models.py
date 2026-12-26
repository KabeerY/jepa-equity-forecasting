from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from worldline_models.ontology import FeatureOntology
from worldline_models.regularizers import (
    RDMReg,
    RedundancyReductionReg,
    SIGReg,
    VICReg,
    VISReg,
)


@dataclass(slots=True)
class EncoderState:
    tokens: torch.Tensor
    latent: torch.Tensor


def _transformer(token_dim: int, heads: int, layers: int, dropout: float) -> nn.Module:
    layer = nn.TransformerEncoderLayer(
        d_model=token_dim,
        nhead=heads,
        dim_feedforward=token_dim * 4,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)


class FeatureTokenEncoder(nn.Module):
    """Per-session stock encoder with explicit natural and artificial missingness."""

    def __init__(
        self,
        ontology: FeatureOntology,
        *,
        token_dim: int = 64,
        latent_dim: int = 64,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ontology = ontology
        self.feature_count = ontology.feature_count
        family_names = ontology.family_names
        family_ids = torch.tensor([family_names.index(name) for name in ontology.families])
        self.register_buffer("family_ids", family_ids, persistent=False)
        self.value_projection = nn.Sequential(
            nn.Linear(1, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
        )
        self.feature_embedding = nn.Embedding(self.feature_count, token_dim)
        self.family_embedding = nn.Embedding(len(family_names), token_dim)
        self.natural_missing_embedding = nn.Parameter(torch.zeros(token_dim))
        self.artificial_mask_embedding = nn.Parameter(torch.zeros(token_dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, token_dim) * 0.02)
        self.reg_token = nn.Parameter(torch.randn(1, 1, token_dim) * 0.02)
        self.encoder = _transformer(token_dim, heads, layers, dropout)
        self.output_norm = nn.LayerNorm(token_dim)
        self.latent_head = nn.Linear(token_dim, latent_dim)

    def forward(
        self,
        values: torch.Tensor,
        natural_missing: torch.Tensor,
        artificial_mask: torch.Tensor,
    ) -> EncoderState:
        if values.shape != natural_missing.shape or values.shape != artificial_mask.shape:
            raise ValueError("stock encoder inputs must share [batch, feature] shape")
        batch, features = values.shape
        if features != self.feature_count:
            raise ValueError(f"expected {self.feature_count} features, received {features}")
        visible_values = values.masked_fill(natural_missing | artificial_mask, 0.0)
        tokens = self.value_projection(visible_values.unsqueeze(-1))
        indices = torch.arange(features, device=values.device)
        tokens = tokens + self.feature_embedding(indices)[None, :, :]
        tokens = tokens + self.family_embedding(self.family_ids)[None, :, :]
        tokens = tokens + natural_missing.unsqueeze(-1) * self.natural_missing_embedding
        tokens = tokens + artificial_mask.unsqueeze(-1) * self.artificial_mask_embedding
        prefix = torch.cat(
            [self.cls_token.expand(batch, -1, -1), self.reg_token.expand(batch, -1, -1)], dim=1
        )
        encoded = self.encoder(torch.cat([prefix, tokens], dim=1))
        feature_tokens = self.output_norm(encoded[:, 2:, :])
        latent = self.latent_head(self.output_norm(encoded[:, 0, :]))
        return EncoderState(tokens=feature_tokens, latent=latent)


class GroupedContextEncoder(nn.Module):
    """One dedicated tower per context family, including a separate event tower."""

    def __init__(
        self,
        ontology: FeatureOntology,
        *,
        token_dim: int = 64,
        latent_dim: int = 64,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ontology = ontology
        self.feature_count = ontology.feature_count
        self.family_names = ontology.family_names
        self.family_indices = [ontology.family_to_indices[name] for name in self.family_names]
        self.towers = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(len(ontology.family_to_indices[name]) * 3, token_dim * 2),
                    nn.GELU(),
                    nn.LayerNorm(token_dim * 2),
                    nn.Linear(token_dim * 2, token_dim),
                )
                for name in self.family_names
            }
        )
        self.family_embedding = nn.Embedding(len(self.family_names), token_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, token_dim) * 0.02)
        self.reg_token = nn.Parameter(torch.randn(1, 1, token_dim) * 0.02)
        self.encoder = _transformer(token_dim, heads, layers, dropout)
        self.output_norm = nn.LayerNorm(token_dim)
        self.latent_head = nn.Linear(token_dim, latent_dim)

    def forward(
        self,
        values: torch.Tensor,
        natural_missing: torch.Tensor,
        artificial_mask: torch.Tensor,
    ) -> EncoderState:
        if values.shape != natural_missing.shape or values.shape != artificial_mask.shape:
            raise ValueError("context encoder inputs must share [batch, feature] shape")
        if values.shape[1] != self.feature_count:
            raise ValueError(f"expected {self.feature_count} features, received {values.shape[1]}")
        visible = values.masked_fill(natural_missing | artificial_mask, 0.0)
        family_tokens: list[torch.Tensor] = []
        for family_index, (name, indices) in enumerate(
            zip(self.family_names, self.family_indices, strict=True)
        ):
            inputs = torch.cat(
                [
                    visible[:, indices],
                    natural_missing[:, indices].float(),
                    artificial_mask[:, indices].float(),
                ],
                dim=1,
            )
            token = self.towers[name](inputs)
            token = token + self.family_embedding.weight[family_index]
            family_tokens.append(token)
        tokens = torch.stack(family_tokens, dim=1)
        batch = values.shape[0]
        prefix = torch.cat(
            [self.cls_token.expand(batch, -1, -1), self.reg_token.expand(batch, -1, -1)], dim=1
        )
        encoded = self.encoder(torch.cat([prefix, tokens], dim=1))
        family_states = self.output_norm(encoded[:, 2:, :])
        latent = self.latent_head(self.output_norm(encoded[:, 0, :]))
        return EncoderState(tokens=family_states, latent=latent)


class LatentTokenPredictor(nn.Module):
    def __init__(self, target_count: int, latent_dim: int, token_dim: int) -> None:
        super().__init__()
        self.queries = nn.Embedding(target_count, token_dim)
        self.network = nn.Sequential(
            nn.Linear(latent_dim + token_dim, token_dim * 2),
            nn.GELU(),
            nn.LayerNorm(token_dim * 2),
            nn.Linear(token_dim * 2, token_dim),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        batch = latent.shape[0]
        queries = self.queries.weight.unsqueeze(0).expand(batch, -1, -1)
        expanded = latent.unsqueeze(1).expand(-1, queries.shape[1], -1)
        return self.network(torch.cat([expanded, queries], dim=-1))


class AuxiliaryGeometry(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        projection_dim: int,
        kind: str,
        *,
        num_slices: int,
        rdm_p: float,
        rdm_location: float,
    ) -> None:
        super().__init__()
        self.kind = kind
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, projection_dim * 2),
            nn.GELU(),
            nn.LayerNorm(projection_dim * 2),
            nn.Linear(projection_dim * 2, projection_dim),
        )
        if kind == "sigreg":
            self.regularizer: nn.Module | None = SIGReg(projection_dim, num_slices=num_slices)
        elif kind == "rdmreg":
            self.regularizer = RDMReg(
                projection_dim,
                num_slices=num_slices,
                p=rdm_p,
                location=rdm_location,
            )
        elif kind in {
            "none",
            "reg_token",
            "vicreg",
            "residual_vicreg",
            "redundancy",
            "residual_redundancy",
            "residual_visreg",
        }:
            self.regularizer = None
        else:
            raise ValueError(f"unknown regularizer: {kind}")

    def forward(
        self, first: torch.Tensor, second: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        first_projected = self.projector(first)
        second_projected = self.projector(second)
        # These losses use trigonometry or sorted projections. Keep their
        # geometry in fp32 instead of inheriting CUDA fp16 autocast.
        with torch.autocast(device_type=first.device.type, enabled=False):
            first_geometry = first_projected.float()
            second_geometry = second_projected.float()
            if self.regularizer is None:
                zero = first_geometry.new_zeros(())
                return zero, zero
            view_loss = F.mse_loss(
                F.normalize(first_geometry, dim=-1),
                F.normalize(second_geometry, dim=-1),
            )
            if self.kind == "sigreg":
                regularizer_loss = self.regularizer(torch.cat([first_geometry, second_geometry]))
            else:
                regularizer_loss = self.regularizer(
                    torch.relu(first_geometry), torch.relu(second_geometry)
                )
            return view_loss, regularizer_loss


class OperationalGeometry(nn.Module):
    """Collapse control on the exact signed latent that Module 3 will consume."""

    def __init__(
        self,
        latent_dim: int,
        kind: str,
        *,
        num_slices: int,
        variance_target: float,
        covariance_weight: float,
        shape_weight: float,
        center_weight: float,
    ) -> None:
        super().__init__()
        self.kind = kind
        self.residualize = kind.startswith("residual_")
        if kind in {"vicreg", "residual_vicreg"}:
            self.regularizer: nn.Module | None = VICReg(
                latent_dim,
                variance_target=variance_target,
                covariance_weight=covariance_weight,
            )
        elif kind in {"redundancy", "residual_redundancy"}:
            self.regularizer = RedundancyReductionReg(
                latent_dim,
                variance_target=variance_target,
                redundancy_weight=covariance_weight,
            )
        elif kind == "residual_visreg":
            self.regularizer = VISReg(
                latent_dim,
                num_slices=num_slices,
                variance_target=variance_target,
                shape_weight=shape_weight,
                center_weight=center_weight,
            )
        else:
            self.regularizer = None
        self.covariance_weight = covariance_weight
        self.shape_weight = shape_weight
        self.center_weight = center_weight

    @staticmethod
    def _group_residuals(latent: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
        if group_ids.ndim != 1 or len(group_ids) != len(latent):
            raise ValueError("group_ids must be one date id per latent row")
        _, inverse = torch.unique(group_ids, sorted=False, return_inverse=True)
        groups = int(inverse.max().item()) + 1 if len(inverse) else 0
        sums = latent.new_zeros((groups, latent.shape[1]))
        sums.index_add_(0, inverse, latent)
        counts = torch.bincount(inverse, minlength=groups).to(latent.dtype).unsqueeze(1)
        means = sums / counts.clamp_min(1.0)
        residuals = latent - means[inverse]
        # A singleton date has no cross-sectional residual and must not create a
        # fake training target. Date-grouped batches normally make this empty.
        valid = counts[inverse, 0] > 1
        return residuals[valid]

    def forward(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        group_ids: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        zero = first.float().sum() * 0.0
        if self.regularizer is None:
            return {
                "view_loss": zero,
                "regularizer_loss": zero,
                "variance_loss": zero,
                "covariance_loss": zero,
                "shape_loss": zero,
                "center_loss": zero,
            }
        with torch.autocast(device_type=first.device.type, enabled=False):
            first_geometry = first.float()
            second_geometry = second.float()
            view_loss = F.smooth_l1_loss(first_geometry, second_geometry, beta=0.5)
            if self.residualize:
                if group_ids is None:
                    raise ValueError(
                        f"{self.kind} requires same-date group ids and date-grouped batches"
                    )
                first_geometry = self._group_residuals(first_geometry, group_ids)
                second_geometry = self._group_residuals(second_geometry, group_ids)
            if len(first_geometry) < 2:
                raise ValueError("operational regularization needs at least two valid rows")
            if isinstance(self.regularizer, (VICReg, RedundancyReductionReg)):
                variance_loss, covariance_loss = self.regularizer(first_geometry, second_geometry)
                shape_loss = zero
                center_loss = zero
                regularizer_loss = variance_loss + self.covariance_weight * covariance_loss
            else:
                variance_loss, shape_loss, center_loss = self.regularizer(
                    first_geometry, second_geometry
                )
                covariance_loss = zero
                regularizer_loss = (
                    variance_loss
                    + self.shape_weight * shape_loss
                    + self.center_weight * center_loss
                )
            return {
                "view_loss": view_loss,
                "regularizer_loss": regularizer_loss,
                "variance_loss": variance_loss,
                "covariance_loss": covariance_loss,
                "shape_loss": shape_loss,
                "center_loss": center_loss,
            }


def _masked_token_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    target_mask: torch.Tensor,
) -> torch.Tensor:
    if not target_mask.any():
        return predicted.sum() * 0.0
    # The backbone can stay mixed-precision while this short-vector
    # normalization remains numerically stable.
    predicted = F.normalize(predicted.float(), dim=-1)
    target = F.normalize(target.detach().float(), dim=-1)
    return (predicted - target).square().mean(dim=-1)[target_mask].mean()


def _observed_feature_mean(tokens: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    weights = observed.to(tokens.dtype).unsqueeze(-1)
    return (tokens * weights).sum(dim=0, keepdim=True) / weights.sum(dim=0, keepdim=True).clamp_min(
        1.0
    )


def _masked_content_token_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    target_mask: torch.Tensor,
    observed: torch.Tensor,
) -> torch.Tensor:
    """Remove static per-feature identity before comparing sample-specific state."""

    if not target_mask.any():
        return predicted.sum() * 0.0
    predicted_float = predicted.float()
    target_float = target.detach().float()
    predicted_residual = predicted_float - _observed_feature_mean(predicted_float, observed)
    target_residual = target_float - _observed_feature_mean(target_float, observed)
    return F.smooth_l1_loss(
        predicted_residual[target_mask],
        target_residual[target_mask],
        beta=0.5,
    )


def _masked_value_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    target_mask: torch.Tensor,
) -> torch.Tensor:
    if not target_mask.any():
        return predicted.sum() * 0.0
    return F.smooth_l1_loss(
        predicted.float()[target_mask],
        target.detach().float()[target_mask],
        beta=0.5,
    )


def _group_feature_residuals(
    values: torch.Tensor,
    observed: torch.Tensor,
    group_ids: torch.Tensor,
) -> torch.Tensor:
    """Remove each sampled date's common feature level without filling absence."""

    if group_ids.ndim != 1 or len(group_ids) != len(values):
        raise ValueError("cross-sectional value targets need one date id per row")
    _, inverse = torch.unique(group_ids, sorted=False, return_inverse=True)
    groups = int(inverse.max().item()) + 1 if len(inverse) else 0
    weights = observed.to(values.dtype)
    sums = values.new_zeros((groups, values.shape[1]))
    counts = values.new_zeros((groups, values.shape[1]))
    sums.index_add_(0, inverse, values * weights)
    counts.index_add_(0, inverse, weights)
    means = sums / counts.clamp_min(1.0)
    return values - means[inverse]


class StockJEPA(nn.Module):
    def __init__(
        self,
        ontology: FeatureOntology,
        *,
        token_dim: int = 64,
        latent_dim: int = 64,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
        projection_dim: int = 64,
        regularizer: str = "rdmreg",
        num_slices: int = 128,
        rdm_p: float = 1.0,
        rdm_location: float = 0.0,
        ema_decay: float = 0.996,
        regularizer_weight: float = 0.02,
        view_weight: float = 0.10,
        objective: str = "latent_token_v1",
        token_weight: float = 1.0,
        value_weight: float = 1.0,
        value_target: str = "raw",
        variance_target: float = 0.25,
        covariance_weight: float = 0.05,
        shape_weight: float = 0.05,
        center_weight: float = 0.01,
    ) -> None:
        super().__init__()
        if objective not in {"latent_token_v1", "value_anchored_v2"}:
            raise ValueError(f"unknown Module 1 objective: {objective}")
        if value_target not in {"raw", "cross_sectional_residual"}:
            raise ValueError(f"unknown masked-value target: {value_target}")
        self.online_encoder = FeatureTokenEncoder(
            ontology,
            token_dim=token_dim,
            latent_dim=latent_dim,
            heads=heads,
            layers=layers,
            dropout=dropout,
        )
        self.target_encoder = deepcopy(self.online_encoder).requires_grad_(False)
        self.predictor = LatentTokenPredictor(ontology.feature_count, latent_dim, token_dim)
        self.value_predictor = nn.Linear(token_dim, 1) if objective == "value_anchored_v2" else None
        self.geometry = AuxiliaryGeometry(
            latent_dim,
            projection_dim,
            regularizer,
            num_slices=num_slices,
            rdm_p=rdm_p,
            rdm_location=rdm_location,
        )
        self.operational_geometry = OperationalGeometry(
            latent_dim,
            regularizer,
            num_slices=num_slices,
            variance_target=variance_target,
            covariance_weight=covariance_weight,
            shape_weight=shape_weight,
            center_weight=center_weight,
        )
        self.ema_decay = ema_decay
        self.regularizer_weight = regularizer_weight
        self.view_weight = view_weight
        self.regularizer_kind = regularizer
        self.objective = objective
        self.token_weight = token_weight
        self.value_weight = value_weight
        self.value_target = value_target

    def forward(
        self,
        values: torch.Tensor,
        natural_missing: torch.Tensor,
        first_mask: torch.Tensor,
        second_mask: torch.Tensor,
        group_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        first = self.online_encoder(values, natural_missing, first_mask)
        second = self.online_encoder(values, natural_missing, second_mask)
        unmasked: EncoderState | None = None
        if self.objective == "value_anchored_v2":
            unmasked = self.online_encoder(
                values,
                natural_missing,
                torch.zeros_like(natural_missing),
            )
        with torch.no_grad():
            self.target_encoder.eval()
            target = self.target_encoder(values, natural_missing, torch.zeros_like(natural_missing))
        predicted = self.predictor(first.latent)
        if self.objective == "value_anchored_v2":
            token_loss = _masked_content_token_loss(
                predicted,
                target.tokens,
                first_mask,
                ~natural_missing,
            )
            if self.value_predictor is None:
                raise RuntimeError("value-anchored objective is missing its value predictor")
            predicted_values = self.value_predictor(predicted).squeeze(-1)
            value_targets = values
            if self.value_target == "cross_sectional_residual":
                if group_ids is None:
                    raise ValueError(
                        "cross-sectional masked-value targets require date-grouped batches"
                    )
                value_targets = _group_feature_residuals(
                    values,
                    ~natural_missing,
                    group_ids,
                )
            value_loss = _masked_value_loss(
                predicted_values,
                value_targets,
                first_mask,
            )
            prediction_loss = self.token_weight * token_loss + self.value_weight * value_loss
        else:
            token_loss = _masked_token_loss(predicted, target.tokens, first_mask)
            value_loss = token_loss.detach() * 0.0
            prediction_loss = token_loss
        auxiliary_view, auxiliary_regularizer = self.geometry(first.latent, second.latent)
        if unmasked is not None:
            operational = self.operational_geometry(
                unmasked.latent,
                unmasked.latent,
                group_ids,
            )
            with torch.autocast(device_type=first.latent.device.type, enabled=False):
                inference_consistency = 0.5 * (
                    F.smooth_l1_loss(first.latent.float(), unmasked.latent.float(), beta=0.5)
                    + F.smooth_l1_loss(second.latent.float(), unmasked.latent.float(), beta=0.5)
                )
        else:
            operational = self.operational_geometry(
                first.latent,
                second.latent,
                group_ids,
            )
            inference_consistency = operational["view_loss"]
        view_loss = auxiliary_view + inference_consistency
        regularizer_loss = auxiliary_regularizer + operational["regularizer_loss"]
        total = prediction_loss + self.view_weight * view_loss
        total = total + self.regularizer_weight * regularizer_loss
        return {
            "loss": total,
            "prediction_loss": prediction_loss,
            "token_loss": token_loss,
            "value_loss": value_loss,
            "view_loss": view_loss,
            "regularizer_loss": regularizer_loss,
            "variance_loss": operational["variance_loss"],
            "covariance_loss": operational["covariance_loss"],
            "shape_loss": operational["shape_loss"],
            "center_loss": operational["center_loss"],
            "latent": unmasked.latent if unmasked is not None else first.latent,
        }

    @torch.no_grad()
    def update_target(self) -> None:
        for target, online in zip(
            self.target_encoder.parameters(), self.online_encoder.parameters(), strict=True
        ):
            target.data.mul_(self.ema_decay).add_(online.data, alpha=1 - self.ema_decay)

    def encode(self, values: torch.Tensor, natural_missing: torch.Tensor) -> torch.Tensor:
        return self.online_encoder(
            values, natural_missing, torch.zeros_like(natural_missing)
        ).latent


class ContextJEPA(nn.Module):
    def __init__(
        self,
        ontology: FeatureOntology,
        *,
        token_dim: int = 64,
        latent_dim: int = 64,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
        projection_dim: int = 64,
        regularizer: str = "sigreg",
        num_slices: int = 128,
        ema_decay: float = 0.996,
        regularizer_weight: float = 0.02,
        view_weight: float = 0.10,
    ) -> None:
        super().__init__()
        self.ontology = ontology
        self.online_encoder = GroupedContextEncoder(
            ontology,
            token_dim=token_dim,
            latent_dim=latent_dim,
            heads=heads,
            layers=layers,
            dropout=dropout,
        )
        self.target_encoder = deepcopy(self.online_encoder).requires_grad_(False)
        self.predictor = LatentTokenPredictor(len(ontology.family_names), latent_dim, token_dim)
        self.geometry = AuxiliaryGeometry(
            latent_dim,
            projection_dim,
            regularizer,
            num_slices=num_slices,
            rdm_p=2.0,
            rdm_location=0.0,
        )
        self.gamma_head = nn.Linear(latent_dim, latent_dim)
        self.beta_head = nn.Linear(latent_dim, latent_dim)
        nn.init.zeros_(self.gamma_head.weight)
        nn.init.zeros_(self.gamma_head.bias)
        nn.init.zeros_(self.beta_head.weight)
        nn.init.zeros_(self.beta_head.bias)
        self.ema_decay = ema_decay
        self.regularizer_weight = regularizer_weight
        self.view_weight = view_weight
        self.regularizer_kind = regularizer

    def _family_target_mask(self, feature_mask: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [feature_mask[:, indices].any(dim=1) for indices in self.online_encoder.family_indices],
            dim=1,
        )

    def forward(
        self,
        values: torch.Tensor,
        natural_missing: torch.Tensor,
        first_mask: torch.Tensor,
        second_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        first = self.online_encoder(values, natural_missing, first_mask)
        second = self.online_encoder(values, natural_missing, second_mask)
        with torch.no_grad():
            self.target_encoder.eval()
            target = self.target_encoder(values, natural_missing, torch.zeros_like(natural_missing))
        predicted = self.predictor(first.latent)
        target_mask = self._family_target_mask(first_mask)
        prediction_loss = _masked_token_loss(predicted, target.tokens, target_mask)
        view_loss, regularizer_loss = self.geometry(first.latent, second.latent)
        total = prediction_loss + self.view_weight * view_loss
        total = total + self.regularizer_weight * regularizer_loss
        gamma = 1.0 + 0.1 * torch.tanh(self.gamma_head(first.latent))
        beta = 0.1 * torch.tanh(self.beta_head(first.latent))
        return {
            "loss": total,
            "prediction_loss": prediction_loss,
            "view_loss": view_loss,
            "regularizer_loss": regularizer_loss,
            "latent": first.latent,
            "gamma": gamma,
            "beta": beta,
        }

    @torch.no_grad()
    def update_target(self) -> None:
        for target, online in zip(
            self.target_encoder.parameters(), self.online_encoder.parameters(), strict=True
        ):
            target.data.mul_(self.ema_decay).add_(online.data, alpha=1 - self.ema_decay)

    def encode(
        self, values: torch.Tensor, natural_missing: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent = self.online_encoder(
            values, natural_missing, torch.zeros_like(natural_missing)
        ).latent
        gamma = 1.0 + 0.1 * torch.tanh(self.gamma_head(latent))
        beta = 0.1 * torch.tanh(self.beta_head(latent))
        return latent, gamma, beta


def representation_model_from_config(
    config: dict[str, Any], ontology: FeatureOntology
) -> StockJEPA | ContextJEPA:
    """Construct an M1/M2 model identically for training, export, and inference."""

    model = config["model"]
    regularization = config["regularization"]
    common = {
        "token_dim": int(model["token_dim"]),
        "latent_dim": int(model["latent_dim"]),
        "heads": int(model["heads"]),
        "layers": int(model["layers"]),
        "dropout": float(model["dropout"]),
        "projection_dim": int(regularization["projection_dim"]),
        "regularizer": regularization["kind"],
        "num_slices": int(regularization["num_slices"]),
        "ema_decay": float(model["ema_decay"]),
        "regularizer_weight": float(regularization["weight"]),
        "view_weight": float(regularization["view_weight"]),
    }
    if config["module"] == "m1":
        objective = config.get("objective", {})
        return StockJEPA(
            ontology,
            **common,
            rdm_p=float(regularization.get("rdm_p", 1.0)),
            rdm_location=float(regularization.get("rdm_location", 0.0)),
            objective=objective.get("kind", "latent_token_v1"),
            token_weight=float(objective.get("token_weight", 1.0)),
            value_weight=float(objective.get("value_weight", 1.0)),
            value_target=objective.get("value_target", "raw"),
            variance_target=float(regularization.get("variance_target", 0.25)),
            covariance_weight=float(regularization.get("covariance_weight", 0.05)),
            shape_weight=float(regularization.get("shape_weight", 0.05)),
            center_weight=float(regularization.get("center_weight", 0.01)),
        )
    if config["module"] == "m2":
        return ContextJEPA(ontology, **common)
    raise ValueError("module must be m1 or m2")
