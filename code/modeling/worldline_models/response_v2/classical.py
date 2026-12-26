"""Auditable no-change, history, ridge/PCA and factor/filter forecast controls."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from .forecasts import PanelForecast
from .schema import digest

CLASSICAL = (
    "NO_CHANGE",
    "HISTORICAL_60",
    "HISTORICAL_252",
    "EWMA_HISTORY",
    "RIDGE",
    "PCA_RIDGE",
    "FACTOR",
    "FACTOR_INDEPENDENT",
    "DISCOUNTED_FACTOR",
    "BOCPD_FACTOR",
)


def _vector(cases, issue: int) -> np.ndarray:
    history = cases.history(issue)
    n = len(cases.asset_ids)
    latest = -1 - cases.features.source_lag
    return np.concatenate(
        [
            history["values"][:, latest],
            np.broadcast_to(history["context"][latest], (n, 12)),
            history["mask"][:, latest],
            np.broadcast_to(history["context_mask"][latest], (n, 12)),
        ],
        axis=-1,
    ).astype(float)


def fit_classical(
    cases, outcomes, origins: np.ndarray, correlations: dict, *, through: str
) -> dict:
    """One fit-only ledger, pooled models, no issuer/ticker embedding or held-out fit."""
    names = np.flatnonzero(cases.fit_assets)
    features, responses, weights, asset_numbers = [], [], [], []
    for t in origins:
        labels = outcomes.batch(np.asarray([t]), names, through=through)
        allowed = labels.valid.numpy()[0]
        x = _vector(cases, int(t))[names][allowed]
        y = labels.daily.numpy()[0, allowed, 0] / cases.transforms.return_unit
        features.append(x)
        responses.append(y)
        weights.append(np.full(len(y), 1 / max(len(y), 1)))
        asset_numbers.extend(names[allowed].tolist())
    x, y, w = np.concatenate(features), np.concatenate(responses), np.concatenate(weights)
    if len(y) < 63:
        raise ValueError("Insufficient common fit examples for pooled ridge")
    center = np.average(x, axis=0, weights=w)
    _, _, components = np.linalg.svd((x - center) * np.sqrt(w[:, None]), full_matrices=False)
    components = components[:4]

    def regression(design):
        design = np.column_stack([np.ones(len(design)), design])
        penalty = np.eye(design.shape[1]) * 4
        penalty[0, 0] = 0
        coefficient = np.linalg.solve(
            design.T @ (design * w[:, None]) + penalty, design.T @ (w * y)
        )
        residual = y - design @ coefficient
        scales = np.full(len(cases.asset_ids), np.sqrt(np.average(residual**2, weights=w)))
        for n in names:
            use = np.asarray(asset_numbers) == n
            if use.any():
                scales[n] = np.sqrt(np.average(residual[use] ** 2, weights=w[use]))
        return {
            "coefficients": coefficient.tolist(),
            "residual_scale": np.maximum(scales, 0.05).tolist(),
        }

    factor_coefficients = np.asarray(correlations["factor_coefficients_in_fixed_units"])
    pooled = factor_coefficients[names].mean(0)
    factor_coefficients[~cases.fit_assets] = pooled
    daily = cases.features.raw_returns / cases.transforms.return_unit
    factor = (
        cases.features.raw_factors - cases.transforms.bank.center
    ) / cases.transforms.bank.scale
    factor_scales = np.full(len(cases.asset_ids), np.nan)
    used_dates = np.asarray(cases.features.panel.sessions) <= through
    used_dates &= np.asarray(cases.features.panel.sessions) >= cases.formation
    for n in names:
        allowed = used_dates & np.isfinite(daily[:, n]) & np.isfinite(factor).all(1)
        # Eligible labels must also have arrived by the fixed fitting boundary.
        cutoff = cases.features.issue_times[
            np.flatnonzero(np.asarray(cases.features.panel.sessions) <= through)[-1]
        ]
        allowed &= cases.features.available_at[:, n, 0] <= cutoff
        allowed &= (cases.features.context_available_at[:, :3] <= cutoff).all(1)
        residual = (
            daily[allowed, n]
            - np.column_stack([np.ones(allowed.sum()), factor[allowed]]) @ factor_coefficients[n]
        )
        factor_scales[n] = max(0.05, float(np.sqrt(np.mean(residual**2))))
    factor_scales[~cases.fit_assets] = float(factor_scales[names].mean())
    result = {
        "schema_version": "response_v2_classical_v1",
        "through": through,
        "fit_issuer_ids": list(cases.transforms.fit_issuer_ids),
        "return_unit": cases.transforms.return_unit,
        "transforms_hash": cases.transforms.content_hash,
        "ridge": regression(x),
        "pca": {
            "center": center.tolist(),
            "components": components.tolist(),
            **regression((x - center) @ components.T),
        },
        "factor_coefficients": factor_coefficients.tolist(),
        "factor_residual_scale": factor_scales.tolist(),
        "correlations": correlations,
        "ridge_penalty": 4,
        "pca_components": 4,
        "filter_policy": {
            "discount": 0.97,
            "bocpd_hazard": 1 / 126,
            "bocpd_max_run": 126,
            "coefficient_prior_covariance": 4,
            "known_noise": "fit-only residual variance",
        },
        "heldout_policy": "pooled fit parameters; own lawful history may update "
        "a declared online filter",
        "external_models": {
            "IPCA": "ineligible: no dated characteristics",
            "pretrained": "no qualified model adapter or pretraining-exposure audit",
        },
    }
    result["model_hash"] = digest(result)
    return result


def _past(cases, issue: int, length: int = 252) -> tuple[np.ndarray, np.ndarray]:
    f = cases.features
    start = max(0, issue - length + 1)
    while f.segment[start] != f.segment[issue]:
        start += 1
    returns = f.raw_returns[start : issue + 1].copy()
    admitted = f.available_at[start : issue + 1, :, 0] <= f.issue_times[issue]
    returns[~admitted] = np.nan
    factor = f.raw_factors[start : issue + 1].copy()
    factor[(f.context_available_at[start : issue + 1, :3] > f.issue_times[issue]).any(1)] = np.nan
    return returns, factor


def _bocpd(
    x: np.ndarray, y: np.ndarray, prior: np.ndarray, sigma: float, *, hazard: float, max_run: int
):
    """Known-noise Bayesian linear run-length filter, explicitly truncated at 126."""
    means, covariances, logp = prior[None].copy(), np.eye(4)[None] * 4, np.zeros(1)
    for row, response in zip(x, y, strict=True):
        projected = covariances @ row
        variance = sigma**2 + projected @ row
        error = response - means @ row
        likelihood = -0.5 * (np.log(2 * np.pi * variance) + error**2 / variance)
        joint = logp + likelihood
        next_logp = np.r_[logsumexp(joint) + np.log(hazard), joint + np.log1p(-hazard)][
            : max_run + 1
        ]
        updated_means = means + projected * (error / variance)[:, None]
        updated_covariances = (
            covariances - np.einsum("ri,rj->rij", projected, projected) / variance[:, None, None]
        )
        means = np.concatenate([prior[None], updated_means])[: max_run + 1]
        covariances = np.concatenate([np.eye(4)[None] * 4, updated_covariances])[: max_run + 1]
        logp = next_logp - logsumexp(next_logp)
    return means, covariances, np.exp(logp)


def classical_forecast(
    model: dict,
    arm: str,
    cases,
    origin: int,
    *,
    lead: int = 0,
    count: int = 512,
    seed: int = 61112061,
) -> PanelForecast:
    if arm not in CLASSICAL:
        raise ValueError("Unknown classical control")
    history, issues, names = cases.batch(np.asarray([origin]), lead=lead, training=False)
    issue = int(issues[0])
    if cases.features.panel.sessions[issue] <= model["through"]:
        raise ValueError("Classical forecast issue does not follow fitting")
    supported = history.present[0].numpy().copy()
    reasons = [None if ok else "input_history_or_factor_support" for ok in supported]
    correlation = np.asarray(
        model["correlations"]["direct" if arm in ("RIDGE", "PCA_RIDGE") else "residual"]
    )
    if arm == "FACTOR_INDEPENDENT":
        correlation = np.eye(len(names))
    factors, noise = cases.scenario_inputs(issues, names, correlation, count=count, seed=seed)
    factors, noise = factors.numpy()[0], noise.numpy()[0]
    unit = model["return_unit"]
    if arm == "NO_CHANGE":
        daily = np.zeros((count, len(names), 21))
    elif arm in ("HISTORICAL_60", "HISTORICAL_252", "EWMA_HISTORY"):
        returns, _ = _past(cases, issue, 60 if arm == "HISTORICAL_60" else 252)
        if arm == "EWMA_HISTORY":
            variance = np.full(len(names), unit**2)
            innovations = np.full_like(returns, np.nan)
            for t, row in enumerate(returns):
                innovations[t] = row / np.sqrt(variance)
                variance = np.where(np.isfinite(row), 0.94 * variance + 0.06 * row**2, variance)
            returns = innovations
        blocks = (
            np.stack([returns[i : i + 21] for i in range(max(0, len(returns) - 20))])
            if len(returns) >= 21
            else np.empty((0, 21, len(names)))
        )
        required = supported & cases.fit_assets
        complete = (
            np.isfinite(blocks[..., required]).all((1, 2))
            if required.any()
            else np.zeros(len(blocks), bool)
        )
        blocks = blocks[complete]
        if len(blocks) < 40:
            supported[:] = False
            reasons = ["fewer_than_40_common_contiguous_history_blocks"] * len(names)
            daily = np.zeros((count, len(names), 21))
        else:
            rng = np.random.default_rng([seed, issue, 61112031])
            chosen = blocks[rng.integers(len(blocks), size=count)]
            supported &= np.isfinite(blocks).all((0, 1))
            if arm == "EWMA_HISTORY":
                chosen = (chosen - blocks.mean(0)) * np.sqrt(variance)[None, None]
            daily = np.nan_to_num(chosen).transpose(0, 2, 1)
            reasons = [None if ok else "missing_declared_shared_history_blocks" for ok in supported]
    elif arm in ("RIDGE", "PCA_RIDGE"):
        x = _vector(cases, issue)
        fitted = model["ridge"] if arm == "RIDGE" else model["pca"]
        if arm == "PCA_RIDGE":
            x = (x - np.asarray(fitted["center"])) @ np.asarray(fitted["components"]).T
        mean = np.column_stack([np.ones(len(names)), x]) @ np.asarray(fitted["coefficients"])
        daily = (
            mean[None, :, None] + np.asarray(fitted["residual_scale"])[None, :, None] * noise
        ) * unit
    else:
        coefficients = np.asarray(model["factor_coefficients"]).copy()
        scales = np.asarray(model["factor_residual_scale"])
        f = (factors - cases.transforms.bank.center) / cases.transforms.bank.scale
        if arm in ("DISCOUNTED_FACTOR", "BOCPD_FACTOR"):
            past, past_f = _past(cases, issue)
            past_f = (past_f - cases.transforms.bank.center) / cases.transforms.bank.scale
            conditional_mean = np.zeros((count, len(names), 21))
            rng = np.random.default_rng([seed, issue, 61112071])
            for n in names:
                use = np.isfinite(past[:, n]) & np.isfinite(past_f).all(1)
                if use.sum() < 63:
                    supported[n] = False
                    reasons[n] = "fewer_than_63_filter_observations"
                    continue
                x = np.column_stack([np.ones(use.sum()), past_f[use]])
                y = past[use, n] / unit
                if arm == "DISCOUNTED_FACTOR":
                    w = 0.97 ** np.arange(len(y) - 1, -1, -1)
                    penalty = np.eye(4) * 4
                    coefficients[n] = np.linalg.solve(
                        x.T @ (x * w[:, None]) + penalty, x.T @ (w * y) + penalty @ coefficients[n]
                    )
                    conditional_mean[:, n] = coefficients[n, 0] + np.einsum(
                        "shf,f->sh", f, coefficients[n, 1:]
                    )
                else:
                    means, cov, prob = _bocpd(
                        x, y, coefficients[n], scales[n], hazard=1 / 126, max_run=126
                    )
                    selected = rng.choice(len(prob), size=count, p=prob)
                    # Posterior coefficient draws are fixed across a sampled 21-day path.
                    sampled = means[selected] + np.einsum(
                        "sij,sj->si",
                        np.linalg.cholesky(cov[selected] + np.eye(4) * 1e-10),
                        rng.standard_normal((count, 4)),
                    )
                    conditional_mean[:, n] = sampled[:, 0, None] + np.einsum(
                        "shf,sf->sh", f, sampled[:, 1:]
                    )
            daily = (conditional_mean + scales[None, :, None] * noise) * unit
        else:
            daily = (
                coefficients[None, :, 0, None]
                + np.einsum("shf,nf->snh", f, coefficients[:, 1:])
                + scales[None, :, None] * noise
            ) * unit
    return PanelForecast(
        np.maximum(daily[..., lead : lead + 20], -1),
        supported,
        reasons,
        issue,
        origin,
        lead,
        seed,
        arm,
        digest({"parent": model["model_hash"], "arm": arm}),
    )
