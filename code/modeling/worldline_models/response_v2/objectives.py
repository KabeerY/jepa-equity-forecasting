"""Date-weighted proper scores and frozen, performance-independent joint queries."""

from __future__ import annotations

import hashlib
from itertools import combinations

import numpy as np
import torch
from torch import Tensor

from .cases import CaseBook, OutcomeBook
from .system import ForecastSystem
from .training import torch_crps


def query_weights(security_ids: tuple[str, ...]) -> dict[str, list[dict]]:
    n = len(security_ids)
    if n < 2:
        return {"train": [], "validation": []}
    pairs = []
    for i, j in combinations(range(n), 2):
        key = hashlib.sha256(
            (
                min(security_ids[i], security_ids[j]) + "|" + max(security_ids[i], security_ids[j])
            ).encode()
        ).hexdigest()
        weights = np.zeros(n)
        weights[i], weights[j] = 0.5, -0.5
        pairs.append((key, {"id": "spread_" + key[:16], "weights": weights.tolist()}))
    pairs.sort(key=lambda x: x[0])
    train = [{"id": "equal_weight_all_declared_legs", "weights": np.full(n, 1 / n).tolist()}]
    train.extend(v for k, v in pairs if int(k, 16) % 2 == 0)
    validation = [v for k, v in pairs if int(k, 16) % 2 == 1][:8]
    train = train[:9]  # one all-name basket plus eight fixed hash-even spreads
    if n >= 3:
        rng = np.random.default_rng(61112041)
        for k in range(4):
            ids = rng.choice(n, 3, replace=False)
            weights = np.zeros(n)
            weights[ids] = 1 / 3
            validation.append({"id": f"seeded_three_name_{k}", "weights": weights.tolist()})
    return {"train": train, "validation": validation}


def date_mean(value: Tensor, allowed: Tensor) -> Tensor:
    count = allowed.sum(-1)
    per_date = torch.where(allowed, value, 0).sum(-1) / count.clamp_min(1)
    dates = count > 0
    return (per_date * dates).sum() / dates.sum().clamp_min(1)


def joint_crps(
    draws: Tensor, actual: Tensor, valid: Tensor, queries: list[dict], scale: Tensor
) -> Tensor:
    values, supported = [], []
    # draws: B,N,S. Signed cash-payoff spreads are never individually floored.
    for query in queries:
        weights = torch.tensor(query["weights"], dtype=draws.dtype, device=draws.device)
        legs = weights != 0
        supported.append(valid[:, legs].all(-1))
        payoff = torch.einsum("bns,n->bs", draws, weights)
        target = torch.einsum("bn,n->b", actual, weights)
        values.append(torch_crps(payoff, target) / scale)
    if not values:
        return draws.sum() * 0
    return date_mean(torch.stack(values, -1), torch.stack(supported, -1))


def paired_loss(
    model: ForecastSystem,
    cases: CaseBook,
    outcomes: OutcomeBook,
    origins: np.ndarray,
    correlations: dict,
    *,
    step: int,
    seed: int,
    through: str,
    count: int = 32,
    conditional_weight: float = 0.50,
) -> tuple[Tensor, Tensor, dict]:
    proper, aux_losses, records = [], [], []
    for lead in (0, 1):
        history, issues, names = cases.batch(origins, lead=lead, training=True)
        labels = outcomes.batch(origins, names, through=through)
        correlation = np.asarray(correlations["direct" if model.arm == "D0" else "residual"])
        factors, residual = cases.scenario_inputs(
            issues, names, correlation, count=count, seed=seed * 100003 + step
        )
        prior, prior_support = None, None
        if model.arm == "A4":
            prior = torch.from_numpy(np.stack([cases.prior(int(t))[names] for t in issues]))
            prior_support = torch.from_numpy(
                np.stack([cases.prior_support(int(t))[names] for t in issues])
            )
        state = model.encode(history, prior)
        paths = model.paths(state, factors, residual, lead=lead)
        cumulative = (1 + paths).cumprod(-1) - 1
        truth = (1 + labels.daily[..., :20]).cumprod(-1) - 1
        valid = labels.valid & history.present
        individual, joint = [], []
        queries = query_weights(tuple(cases.asset_ids[n] for n in names))["train"]
        for j, horizon in enumerate((1, 5, 20)):
            draws = cumulative[..., horizon - 1].permute(0, 2, 1)
            actual = truth[..., horizon - 1]
            individual.append(
                date_mean(torch_crps(draws, actual) / labels.scales[None, :, j], valid)
            )
            pooled = torch.tensor(float(cases.transforms.pooled_target_scales[j]))
            joint.append(joint_crps(draws, actual, valid, queries, pooled))
        # Conditional labels are a training-only auxiliary. Operational inference never
        # receives these factors; the exact coefficient is matched across all arms.
        actual_factors = labels.factors[:, None].expand(-1, count, -1, -1)
        conditional = model.paths(state, actual_factors, residual, lead=lead, conditional=True)
        conditional_scores = torch_crps(
            conditional.permute(0, 2, 3, 1) / model.return_unit,
            labels.daily[..., :20] / model.return_unit,
        ).mean(-1)
        paired = date_mean(conditional_scores, valid)
        observable = (
            torch.stack(individual).mean()
            + 0.25 * torch.stack(joint).mean()
            + conditional_weight * paired
        )
        auxiliary, support = model.auxiliary(
            state,
            history,
            labels,
            prior=prior,
            prior_support=prior_support,
            issuer_ids=tuple(cases.issuer_ids[n] for n in names),
        )
        proper.append(observable)
        aux_losses.append(auxiliary)
        records.append(
            {
                "lead": lead,
                "individual": float(torch.stack(individual).mean().detach()),
                "joint": float(torch.stack(joint).mean().detach()),
                "conditional": float(paired.detach()),
                "auxiliary": float(auxiliary.detach()),
                **support,
            }
        )
    return torch.stack(proper).mean(), torch.stack(aux_losses).mean(), {"leads": records}
