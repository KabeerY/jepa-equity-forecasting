"""Actual characteristic-instrumented latent factors, fitted by bounded ALS.

The latent factors are estimated jointly from the training cross-section, not
renamed observed ETFs. Held-out issued forecasts do not observe those factors.
"""

from __future__ import annotations

import numpy as np
import joblib

from .common import CONFIG, RUN, read
from .assessment import score
from .features import raw_cache


def characteristics(raw, rows):
    # Source.raw layout: 26 prior/mask, 26 stock/mask, 80 context/mask,
    # then current facts followed by their observation masks.
    return np.column_stack(
        (np.ones(len(rows)), raw[rows, :26], raw[rows, 132:156])
    ).astype(float)


def als(z, y, date_index, rank, max_iterations=20, tolerance=1e-4, seed=161160):
    dates, inverse = np.unique(date_index, return_inverse=True)
    t, p = len(dates), z.shape[1]
    xx, xy, yy = np.zeros((t, p, p)), np.zeros((t, p)), np.zeros(t)
    for j in range(t):
        rows = inverse == j
        x, value = z[rows], y[rows]
        xx[j], xy[j], yy[j] = x.T @ x / len(x), x.T @ value / len(x), np.mean(value**2)
    rng = np.random.default_rng(seed)
    gamma, _ = np.linalg.qr(rng.normal(size=(p, rank)))
    curve = []
    for iteration in range(max_iterations):
        system = np.einsum("ik,tij,jl->tkl", gamma, xx, gamma)
        rhs = xy @ gamma
        factors = np.linalg.solve(system + 1e-6 * np.eye(rank), rhs[..., None])[..., 0]
        matrix = np.einsum(
            "tk,tl,tij->ikjl", factors, factors, xx, optimize=True
        ).reshape(p * rank, p * rank)
        right = np.einsum("ti,tk->ik", xy, factors).reshape(-1)
        gamma = np.linalg.solve(matrix + 1e-4 * t * np.eye(p * rank), right).reshape(
            p, rank
        )
        gamma, rotation = np.linalg.qr(gamma)
        factors = factors @ rotation.T
        b = np.einsum("ik,tk->ti", gamma, factors)
        loss = float(
            np.mean(yy - 2 * (b * xy).sum(-1) + np.einsum("ti,tij,tj->t", b, xx, b))
        )
        curve.append(loss)
        if iteration and abs(curve[-2] - loss) / max(abs(curve[-2]), 1e-12) < tolerance:
            break
    return {
        "gamma": gamma,
        "factors": factors,
        "dates": dates,
        "curve": curve,
        "rank": rank,
        "iterations": len(curve),
        "latent_factors_estimated": True,
        "training_loss": curve[-1],
        "initial_loss": float(np.mean(yy)),
    }


def fit(data, rank):
    raw = raw_cache(data)
    valid = (data.data["role"] == "fit") & data.data["target_mask"][:, 0]
    rows = np.flatnonzero(valid)
    z = characteristics(raw, rows)
    y = np.asarray(data.data["target"][rows, 0]) / np.asarray(
        data.data["sigma_daily"][rows]
    )
    dates = np.asarray(data.data["issue"][rows])
    cfg = read(CONFIG)
    model = als(z, y, dates, rank, cfg["ipca_max_iterations"], cfg["ipca_tolerance"])
    factor = model.pop("factors")
    unique = model["dates"]
    index = np.searchsorted(unique, dates)
    exposure = z @ model["gamma"]
    residual = y - (exposure * factor[index]).sum(-1)
    assets = np.asarray(data.data["asset"][rows])
    weights = np.asarray(data.data["date_weight"][rows])
    global_noise = float(np.average(residual**2, weights=weights))
    total = np.bincount(assets, weights=weights, minlength=len(data.source.ciks))
    squared = np.bincount(
        assets, weights=weights * residual**2, minlength=len(data.source.ciks)
    )
    model["residual_variance_by_asset"] = (squared + 20 * global_noise) / (total + 20)
    model["residual_global_variance"] = global_noise
    model["factor_covariance"] = np.atleast_2d(np.cov(factor, rowvar=False, bias=True))
    _, first = np.unique(dates, return_index=True)
    market = np.asarray(data.data["condition"][rows[first], 0, :3])
    known = np.asarray(data.data["condition_mask"][rows[first], 0]) & np.isfinite(
        market
    ).all(1)
    market = market[known]
    factor_observed = factor[known]
    model["factor_on_market"] = np.linalg.solve(
        market.T @ market + 0.01 * len(market) * np.eye(3), market.T @ factor_observed
    )
    model["issued_factor_mean"] = (
        "zero; no held-out cross-sectional return or future ETF is observed"
    )
    model["fit_rows"] = len(rows)
    return model


def predict(model, data):
    raw = raw_cache(data)
    b = characteristics(raw, np.arange(len(data))) @ model["gamma"]
    assets = np.asarray(data.data["asset"])
    noise = model["residual_variance_by_asset"][assets]
    variance = np.einsum("bi,ij,bj->b", b, model["factor_covariance"], b) + noise
    sigma = np.asarray(data.data["sigma_daily"])
    total = sigma * np.sqrt(np.maximum(variance, 1e-8))
    scale = np.clip(total[:, None] * np.sqrt([1, 5, 20]), 1e-5, 3).astype(np.float32)
    u = np.asarray(data.data["condition"][:, 2, :3]) * np.sqrt(20)
    conditional_factor = u @ model["factor_on_market"]
    conditional = (b * conditional_factor).sum(-1) * sigma
    normal = read(RUN / "target_normalization.json")
    aux = np.column_stack(
        (conditional, np.log(total), np.full(len(data), normal["activity"]["center"]))
    )
    return (
        np.ones((*scale.shape, 1), np.float32),
        np.zeros((*scale.shape, 1), np.float32),
        scale[..., None],
    ), aux


def fit_controls(fit_data, selection):
    models, records = [], []
    for j, rank in enumerate(read(CONFIG)["ipca_ranks"]):
        folder = RUN / "classical/IPCA"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"rank_{rank}.joblib"
        if path.exists():
            model = joblib.load(path)
        else:
            model = fit(fit_data, rank)
            temporary = path.with_suffix(".tmp.joblib")
            joblib.dump(model, temporary, compress=3)
            temporary.replace(path)
        parameters, aux = predict(model, selection)
        report, _ = score(parameters, aux, selection, "issuer_validation")
        models.append(model)
        records.append(
            {
                "name": f"IPCA_{j}",
                "rank": rank,
                "validation": report,
                "iterations": model["iterations"],
                "training_loss_curve": model["curve"],
                "claim": "joint characteristic-instrumented latent-factor ALS; zero issued factor mean",
            }
        )
    return models, records
