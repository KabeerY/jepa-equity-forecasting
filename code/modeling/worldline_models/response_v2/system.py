"""Operational forecasts and identifiable training-only response objectives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cases import LabelBatch
from .state import HistoryBatch, ResponseCore
from .transforms import FittedTransforms

ARMS = ("D0", "A0", "A1", "A2", "A3", "A4", "A5", "A5_SHUFFLED")


@dataclass
class EncodedIssue:
    z: Tensor
    context: Tensor
    pool: Tensor
    combined: Tensor
    intercept: Tensor
    slopes: Tensor
    scale: Tensor
    direct_intercept: Tensor
    direct_scale: Tensor


class ForecastSystem(nn.Module):
    def __init__(self, transforms: FittedTransforms, arm: str):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown principal arm")
        self.arm = arm
        self.core = ResponseCore(
            torch.tensor(transforms.bank.anchors.copy(), dtype=torch.float32),
            transforms.bank.bandwidth,
        )
        # All arms register identical modules in identical order for paired initializations.
        self.direct_head = nn.Sequential(nn.Linear(193, 128), nn.GELU(), nn.Linear(128, 2))
        self.prior_projection = nn.Linear(8, 132, bias=False)
        nn.init.zeros_(self.prior_projection.weight)
        self.register_buffer("return_unit", torch.tensor(transforms.return_unit))
        self.register_buffer(
            "factor_center", torch.tensor(transforms.bank.center.copy(), dtype=torch.float32)
        )
        self.register_buffer(
            "factor_scale", torch.tensor(transforms.bank.scale.copy(), dtype=torch.float32)
        )
        self.register_buffer(
            "return_quantiles",
            torch.tensor(transforms.return_quantiles.copy(), dtype=torch.float32),
        )

    def encode(self, history: HistoryBatch, prior: Tensor | None = None) -> EncodedIssue:
        z, c, pool = self.core.encode(history)
        b, n, _ = z.shape
        combined = torch.cat(
            [
                z,
                c[:, None].expand(-1, n, -1),
                pool[:, None].expand(-1, n, -1),
                history.lead[:, None, None].expand(-1, n, 1),
            ],
            -1,
        )
        response, direct = self.core.head(combined), self.direct_head(combined)
        intercept = response[..., 0]
        if self.arm == "A4":
            if prior is None or prior.shape != (b, n, 8):
                raise ValueError("Prior/residual arm needs its lawful OOF prior")
            intercept = intercept + prior[..., 0] / 5
        return EncodedIssue(
            z,
            c,
            pool,
            combined,
            intercept,
            response[..., 1:4],
            F.softplus(response[..., 4]) + 0.05,
            direct[..., 0],
            F.softplus(direct[..., 1]) + 0.05,
        )

    def paths(
        self,
        state: EncodedIssue,
        factors: Tensor,
        residual: Tensor,
        *,
        lead: int,
        conditional: bool = False,
    ) -> Tensor:
        if factors.shape[-1] != 3 or factors.shape[-2] != 21 or residual.shape[-1] != 21:
            raise ValueError("The paired path law requires 21 forward steps")
        # Named factor coordinates are separate from generic feature z-scores.
        factors = (factors - self.factor_center) / self.factor_scale
        if self.arm == "D0" and not conditional:
            mean = state.direct_intercept[:, None, :, None]
            scale = state.direct_scale
        else:
            mean = state.intercept[:, None, :, None] + torch.einsum(
                "bshf,bnf->bsnh", factors, state.slopes
            )
            scale = state.scale
        daily = (mean + scale[:, None, :, None] * residual) * self.return_unit
        # In the conditional objective factors start at v+1 for either issue lead.
        offset = 0 if conditional else lead
        return daily[..., offset : offset + 20].clamp_min(-1)

    def _predict(
        self, state: EncodedIssue, history: HistoryBatch, anchors: Tensor, prior: Tensor | None
    ) -> Tensor:
        b, n, _ = state.z.shape
        k = len(anchors)
        inputs = torch.cat(
            [
                state.z[:, :, None].expand(-1, -1, k, -1),
                state.context[:, None, None].expand(-1, n, k, -1),
                anchors[None, None].expand(b, n, -1, -1),
                history.lead[:, None, None, None].expand(-1, n, k, 1),
            ],
            -1,
        )
        if self.arm == "A4":
            inputs = inputs + self.prior_projection(prior)[:, :, None]
        return self.core.predictor(inputs)

    def auxiliary(
        self,
        state: EncodedIssue,
        history: HistoryBatch,
        labels: LabelBatch,
        *,
        prior: Tensor | None = None,
        prior_support: Tensor | None = None,
        issuer_ids: tuple[str, ...],
    ) -> tuple[Tensor, dict]:
        zero = state.z.sum() * 0
        if self.arm in ("D0", "A0"):
            return zero, {
                "supported_assets": 0,
                "candidate_assets": int(labels.valid.sum()),
                "objective": "none",
            }
        responses = labels.daily / self.return_unit
        factors = (labels.factors - self.factor_center) / self.factor_scale
        if self.arm != "A4":
            responses, factors = responses[..., :20], factors[:, :20]
        # All auxiliary targets are detached, including the EMA value map.
        valid = labels.valid[..., None].expand_as(responses) & torch.isfinite(responses)
        b, n, _ = responses.shape
        conditioned = self.arm in ("A1", "A3")
        anchors = self.core.anchors if conditioned else torch.zeros_like(self.core.anchors[:1])
        with torch.no_grad():
            if conditioned:
                weights, support = self.core._weights(factors[:, None].expand(-1, n, -1, -1), valid)
                if self.arm == "A1":
                    values = (responses[..., None] <= self.return_quantiles).float()
                else:
                    values = self.core.teacher(responses[..., None])
                target = torch.einsum("bnkt,bntd->bnkd", weights, values)
            elif self.arm == "A4":
                target = torch.cat([labels.statistics, labels.statistics - prior], -1)[:, :, None]
                if prior_support is None:
                    raise ValueError("A4 auxiliary needs the OOF prior support mask")
                support = (labels.valid & prior_support)[..., None]
            elif self.arm in ("A5", "A5_SHUFFLED"):
                permitted = history.peer_eligible & history.present
                past = history.past_responses
                past_valid = history.mask[..., 0].bool()
                projected, supported = [], []
                future_peer_returns = (
                    responses.roll(1, 0) if self.arm == "A5_SHUFFLED" else responses
                )
                future_peer_valid = valid.roll(1, 0) if self.arm == "A5_SHUFFLED" else valid
                for j in range(n):
                    different = torch.tensor(
                        [issuer_ids[k] != issuer_ids[j] for k in range(n)], device=past.device
                    )
                    peer = permitted & different[None]
                    past_peer_valid = peer[..., None] & past_valid
                    past_count = past_peer_valid.sum(1)
                    peer_past = (past * past_peer_valid).sum(1) / past_count.clamp_min(1)
                    paired = past_valid[:, j] & (past_count >= 2)
                    count = paired.sum(1)
                    xmean = (peer_past * paired).sum(1) / count.clamp_min(1)
                    ymean = (past[:, j] * paired).sum(1) / count.clamp_min(1)
                    x = (peer_past - xmean[:, None]) * paired
                    y = (past[:, j] - ymean[:, None]) * paired
                    denominator = x.square().sum(1)
                    loading = (x * y).sum(1) / denominator.clamp_min(1e-8)
                    fpvalid = peer[..., None] & future_peer_valid
                    fpcount = fpvalid.sum(1)
                    peer_future = (future_peer_returns * fpvalid).sum(1) / fpcount.clamp_min(1)
                    future_ok = fpcount >= 2
                    packet = loading[:, None] * peer_future
                    tokens = self.core.teacher(packet[..., None])
                    target_j = (tokens * future_ok[..., None]).sum(1) / future_ok.sum(1).clamp_min(
                        1
                    )[:, None]
                    projected.append(target_j)
                    supported.append(
                        (count >= 63)
                        & (denominator > 1e-8)
                        & (future_ok.sum(1) >= 12)
                        & labels.valid[:, j]
                    )
                target = torch.stack(projected, 1)[:, :, None]
                support = torch.stack(supported, 1)[..., None]
            else:  # A2: one unconditioned packet, same 16-output predictor.
                tokens = self.core.teacher(responses[..., None])
                count = valid.sum(-1)
                target = ((tokens * valid[..., None]).sum(-2) / count.clamp_min(1)[..., None])[
                    :, :, None
                ]
                support = (labels.valid & (count >= 12))[..., None]
        prediction = self._predict(state, history, anchors, prior)
        error = (prediction - target).square().mean(-1)
        count = support.sum(-1)
        asset_valid = (count > 0) & labels.valid & history.present
        per_asset = (error * support).sum(-1) / count.clamp_min(1)
        per_date = (per_asset * asset_valid).sum(-1) / asset_valid.sum(-1).clamp_min(1)
        loss = per_date.mean()
        return loss, {
            "supported_assets": int(asset_valid.sum()),
            "candidate_assets": int((labels.valid & history.present).sum()),
            "supported_anchors": int(support.sum()),
            "objective": self.arm,
        }

    @torch.no_grad()
    def update_teacher(self) -> None:
        self.core.update_teacher()


def fit_correlations(cases, *, through: str = "2018-12-31", shrinkage: float = 0.1) -> dict:
    """Fit-only direct/residual joint laws; unseen issuers have identity correlations."""
    import pandas as pd

    f, p = cases.features, cases.features.panel
    cutoff_day = cases.clock.calendar.date_to_session(pd.Timestamp(through), direction="previous")
    cutoff = pd.Timestamp(cases.clock.issue(cutoff_day.strftime("%Y-%m-%d"))).value
    dates = np.asarray(p.sessions)
    row = (dates >= cases.formation) & (dates <= through)
    factors = f.raw_factors[row]
    factor_valid = np.isfinite(factors).all(1) & (f.context_available_at[row, :3] <= cutoff).all(1)
    x = (factors - cases.transforms.bank.center) / cases.transforms.bank.scale
    returns = f.raw_returns[row] / cases.transforms.return_unit
    permitted = np.isfinite(returns) & (f.available_at[row, :, 0] <= cutoff) & factor_valid[:, None]
    residual = returns.copy()
    beta = np.zeros((len(cases.asset_ids), 4))
    for n in np.flatnonzero(cases.fit_assets):
        use = permitted[:, n]
        design = np.column_stack([np.ones(use.sum()), x[use]])
        penalty = np.diag([0, 4, 4, 4])
        beta[n] = np.linalg.solve(design.T @ design + penalty, design.T @ returns[use, n])
        residual[:, n] -= np.column_stack([np.ones(len(x)), np.nan_to_num(x)]) @ beta[n]

    def correlation(values):
        ids = np.flatnonzero(cases.fit_assets)
        allowed = permitted[:, ids]
        v = values[:, ids]
        mean = np.where(allowed, v, 0).sum(0) / allowed.sum(0).clip(1)
        centered = np.where(allowed, v - mean, 0)
        norm = np.sqrt((centered**2).sum(0))
        centered /= np.maximum(norm, 1e-12)
        corr = centered.T @ centered
        np.fill_diagonal(corr, 1)
        corr = (1 - shrinkage) * corr + shrinkage * np.eye(len(ids))
        out = np.eye(len(cases.asset_ids))
        out[np.ix_(ids, ids)] = corr
        np.linalg.cholesky(out)
        return out.tolist()

    return {
        "through": through,
        "shrinkage": shrinkage,
        "fit_issuer_ids": list(cases.transforms.fit_issuer_ids),
        "direct": correlation(returns),
        "residual": correlation(residual),
        "factor_coefficients_in_fixed_units": beta.tolist(),
        "heldout_cross_correlations": "identity; never estimated from held-out outcomes",
    }
