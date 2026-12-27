"""Fit-only pooled feature units, payoff scales and frozen response coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

from .features import FeaturePanel
from .schema import digest
from .targets import AnchorBank, fit_anchor_bank
from .windows import SessionClock


def _moments(values: np.ndarray, allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axes = tuple(range(values.ndim - 1))
    valid = np.isfinite(values) & allowed
    count = valid.sum(axis=axes)
    mean = np.divide(
        np.where(valid, values, 0).sum(axis=axes),
        count,
        out=np.zeros(values.shape[-1]),
        where=count > 0,
    )
    variance = np.divide(
        np.where(valid, (values - mean) ** 2, 0).sum(axis=axes),
        count,
        out=np.zeros_like(mean),
        where=count > 0,
    )
    scale = np.sqrt(variance)
    return mean, np.where((count > 1) & (scale > 0), scale, 1.0)


@dataclass(frozen=True)
class FittedTransforms:
    asset_mean: np.ndarray
    asset_scale: np.ndarray
    context_mean: np.ndarray
    context_scale: np.ndarray
    return_unit: float
    target_scales: dict[str, list[float]]
    pooled_target_scales: np.ndarray
    return_quantiles: np.ndarray
    bank: AnchorBank
    fit_through: str
    fit_issuer_ids: tuple[str, ...]
    fit_origin_sessions: tuple[str, ...]

    def __post_init__(self) -> None:
        if not np.isfinite(self.return_unit) or self.return_unit <= 0:
            raise ValueError("Invalid physical return unit")
        for name in (
            "asset_mean",
            "asset_scale",
            "context_mean",
            "context_scale",
            "pooled_target_scales",
            "return_quantiles",
        ):
            value = getattr(self, name)
            if not np.isfinite(value).all():
                raise ValueError("Nonfinite fitted transform")
            value.setflags(write=False)
        for value in (self.bank.center, self.bank.scale, self.bank.anchors):
            value.setflags(write=False)
        object.__setattr__(
            self,
            "target_scales",
            MappingProxyType({name: tuple(values) for name, values in self.target_scales.items()}),
        )

    def to_dict(self) -> dict:
        return {
            "asset_mean": self.asset_mean.tolist(),
            "asset_scale": self.asset_scale.tolist(),
            "context_mean": self.context_mean.tolist(),
            "context_scale": self.context_scale.tolist(),
            "return_unit": self.return_unit,
            "target_scales": {name: list(values) for name, values in self.target_scales.items()},
            "pooled_target_scales": self.pooled_target_scales.tolist(),
            "return_quantiles": self.return_quantiles.tolist(),
            "bank": {
                "center": self.bank.center.tolist(),
                "scale": self.bank.scale.tolist(),
                "anchors": self.bank.anchors.tolist(),
                "bandwidth": self.bank.bandwidth,
                "fit_through": self.bank.fit_through,
                "input_hash": self.bank.input_hash,
            },
            "fit_through": self.fit_through,
            "fit_issuer_ids": list(self.fit_issuer_ids),
            "fit_origin_sessions": list(self.fit_origin_sessions),
        }

    @property
    def content_hash(self) -> str:
        return digest(self.to_dict())

    @classmethod
    def from_dict(cls, value: dict) -> FittedTransforms:
        bank = dict(value["bank"])
        for name in ("center", "scale", "anchors"):
            bank[name] = np.asarray(bank[name], dtype=np.float64)
        fields = dict(value)
        fields["bank"] = AnchorBank(**bank)
        for name in (
            "asset_mean",
            "asset_scale",
            "context_mean",
            "context_scale",
            "pooled_target_scales",
            "return_quantiles",
        ):
            fields[name] = np.asarray(fields[name], dtype=np.float64)
        for name in ("fit_issuer_ids", "fit_origin_sessions"):
            fields[name] = tuple(fields[name])
        return cls(**fields)

    def normalize(self, history: dict) -> dict:
        result = dict(history)
        result["values"] = np.where(
            history["mask"], (history["values"] - self.asset_mean) / self.asset_scale, 0
        ).astype(np.float32)
        result["context"] = np.where(
            history["context_mask"],
            (history["context"] - self.context_mean) / self.context_scale,
            0,
        ).astype(np.float32)
        result["past_responses"] = (history["raw_returns"] / self.return_unit).astype(np.float32)
        result["factor_history"] = np.where(
            history["context_mask"][..., :3], self.bank.standardized(history["raw_factors"]), 0
        ).astype(np.float32)
        return result

    def scales_for(self, security_ids: tuple[str, ...]) -> np.ndarray:
        return np.asarray(
            [
                self.target_scales.get(name, self.pooled_target_scales.tolist())
                for name in security_ids
            ],
            dtype=float,
        )


def fit_transforms(
    features: FeaturePanel,
    fit_assets: np.ndarray,
    clock: SessionClock,
    *,
    formation: str,
    through: str = "2018-12-31",
    seed: int = 61111,
) -> FittedTransforms:
    if fit_assets.shape != (len(features.asset_indices),) or not fit_assets.any():
        raise ValueError("No permitted fit issuers")
    last = clock.calendar.date_to_session(pd.Timestamp(through), direction="previous")
    cutoff = pd.Timestamp(clock.issue(last.strftime("%Y-%m-%d"))).value
    dates = np.asarray(features.panel.sessions)
    training = (dates >= formation) & (dates <= through)
    asset_allowed = (
        training[:, None, None] & fit_assets[None, :, None] & (features.available_at <= cutoff)
    )
    context_allowed = training[:, None] & (features.context_available_at <= cutoff)
    amean, ascale = _moments(features.values, asset_allowed)
    cmean, cscale = _moments(features.context, context_allowed)
    r = features.raw_returns
    rvalid = (
        training[:, None]
        & fit_assets[None]
        & np.isfinite(r)
        & (features.available_at[..., 0] <= cutoff)
    )
    if rvalid.sum() < 63:
        raise ValueError("Fewer than 63 permitted fit returns")
    return_unit = max(0.001, float(r[rvalid].std()))
    quantiles = np.quantile(r[rvalid] / return_unit, (np.arange(16) + 0.5) / 16)
    factor_valid = (
        training
        & np.isfinite(features.raw_factors).all(1)
        & (features.context_available_at[:, :3] <= cutoff).all(1)
    )
    bank = fit_anchor_bank(features.raw_factors[factor_valid], through, seed=seed)
    permitted_origins = {}
    for t in np.flatnonzero(training):
        if t == 0 or features.segment[t - 1] != features.segment[t]:
            permitted_origins[int(t)] = np.zeros_like(fit_assets)
        else:
            permitted_origins[int(t)] = features.input_mask(int(t)) & features.input_mask(
                int(t - 1)
            )
    per_name: dict[str, list[float]] = {}
    used_origins = set()
    for n in np.flatnonzero(fit_assets):
        panel_n = int(features.asset_indices[n])
        rows = []
        for t in np.flatnonzero(training):
            if not permitted_origins[int(t)][n]:
                continue
            if clock.shift(features.panel.sessions[t], 21) > through:
                continue
            if features.panel.outcome_available_at(int(t), 21, panel_n, clock) > cutoff:
                continue
            realized, _ = features.panel.realization(int(t), 21, panel_n, clock)
            if realized is None:
                continue
            rows.append(np.abs(realized[0][[0, 4, 19]]))
            used_origins.add(features.panel.sessions[t])
        if rows:
            per_name[features.panel.security_ids[panel_n]] = np.maximum(
                np.mean(rows, axis=0), 0.001
            ).tolist()
    if not per_name:
        raise ValueError("No matured fit payoffs for normalization")
    pooled = np.mean(list(per_name.values()), axis=0)
    issuer_ids = tuple(
        sorted(
            {
                features.panel.issuer_ids[int(features.asset_indices[n])]
                for n in np.flatnonzero(fit_assets)
            }
        )
    )
    return FittedTransforms(
        amean,
        ascale,
        cmean,
        cscale,
        return_unit,
        per_name,
        pooled,
        quantiles,
        bank,
        through,
        issuer_ids,
        tuple(sorted(used_origins)),
    )
