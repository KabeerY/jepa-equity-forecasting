"""Physical response readouts and constructed falsifiers; economic evidence stays separate."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..company_features_v3 import _age, _loadings
from .objectives import tensor_batch

WORLDS = (
    "stable",
    "market_volatility",
    "issuer_slope",
    "common_slope",
    "issuer_residual_scale",
    "weak_excitation",
    "missingness",
    "sector_slope",
)


def wilson(k, n):
    if n == 0:
        return None
    z, p = 1.96, k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z / d * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float(center - half), float(center + half)]


def episodes(alerts, eligible, *, persistence=3, window=5, decluster=60):
    """Sequential 3-of-5 rule, with a 60-session refractory interval."""
    output, last = [], -decluster
    for t in range(window - 1, len(alerts)):
        if (
            eligible[t - window + 1 : t + 1].all()
            and alerts[t - window + 1 : t + 1].sum() >= persistence
            and t - last >= decluster
        ):
            output.append(t)
            last = t
    return output


def physical_change(before, after):
    delta = after["beta"] - before["beta"]
    common = delta[..., 1:, :].mean(-2)
    specific = delta[..., 0, :] - common
    scale = np.log(
        np.maximum(after["scale"][..., 0], 1e-8) / np.maximum(before["scale"][..., 0], 1e-8)
    )
    return {"specific": specific, "common": common, "log_scale_change": scale}


def histories(stats, seed, world, *, days=432, names=8):
    """Causal 252-session slow features and 126-session neural inputs from one t7 world."""
    rng = np.random.default_rng(seed)
    unit = np.asarray(stats["factor_scale"])
    center = np.asarray(stats["factor_center"])
    z = rng.normal(size=(days, 3))
    # A common heavy-tailed volatility process and autocorrelated residual volatility.
    vol = np.zeros(days)
    for t in range(1, days):
        vol[t] = 0.9 * vol[t - 1] + rng.normal(0, 0.08)
    f = z * unit
    beta = rng.normal(0, 0.4, (names, 3)) + [1, 0, 0]
    coefficients = np.broadcast_to(beta, (days, names, 3)).copy()
    noise = rng.standard_t(7, (days, names)) * np.sqrt(5 / 7)
    scale = stats["pooled_scale"] * 0.65 * np.exp(vol)
    boundary = 256
    if world == "market_volatility":
        f[boundary:, 0] *= 2
    elif world == "issuer_slope":
        coefficients[boundary:, 0, 0] += 0.45
    elif world == "common_slope":
        coefficients[boundary:, :, 0] += 0.45
    elif world == "sector_slope":
        coefficients[boundary:, :3, 0] += 0.45
    elif world == "issuer_residual_scale":
        noise[boundary:, 0] *= 2
    elif world == "weak_excitation":
        f[:, 2] *= 0.02
    elif world not in ("stable", "missingness"):
        raise ValueError(world)
    r = np.einsum("tf,tnf->tn", f, coefficients) + scale[:, None] * noise
    if world == "missingness":
        missing = rng.uniform(size=r.shape) < np.linspace(0.0, 0.12, days)[:, None]
        r[missing] = np.nan
    load, counts = _loadings(r, f + center)
    vol20 = pd.DataFrame(r).rolling(20, min_periods=20).std(ddof=0).to_numpy()
    good = np.isfinite(r) & (r > -1)
    level = np.vstack([np.zeros((1, names)), np.log1p(np.where(good, r, 0)).cumsum(0)])
    high = pd.DataFrame(level).rolling(61, min_periods=61).max().to_numpy()[1:]
    drawdown = np.expm1(level[1:] - high)
    full = pd.DataFrame(good).rolling(60, min_periods=60).sum().to_numpy() == 60
    drawdown[~full] = np.nan
    stock = np.concatenate([np.stack([r, vol20, 0.01 + 2 * abs(r), drawdown], -1), load], -1)
    market = np.c_[f + center, pd.DataFrame(f).rolling(20, min_periods=20).std(ddof=0).to_numpy()]
    return stock, market, counts


def at_history(stats, arrays, issue):
    stock, market, counts = arrays
    x, c = stock[issue - 125 : issue + 1].copy(), market[issue - 125 : issue + 1].copy()
    # Same one-session source delay as the financial pipeline.
    x[-1], c[-1] = np.nan, np.nan
    xm, cm = np.isfinite(x), np.isfinite(c)
    xs, cs = np.where(xm, x, 0).transpose(1, 0, 2), np.where(cm, c, 0)
    masks = xm.transpose(1, 0, 2)
    names = x.shape[1]
    beta = np.zeros((names, 3))
    support = np.zeros(names)
    for j in range(names):
        indices = np.flatnonzero(masks[j, :, 4])
        if len(indices):
            beta[j] = xs[j, indices[-1], 4:7]
            support[j] = counts[issue - 125 + indices[-1], j]
    f = cs[None, 1:, :3] - np.asarray(stats["factor_center"])
    valid = masks[:, 1:, 0] & masks[:, :-1, 4:7].all(-1) & cm[None, 1:, :3].all(-1)
    residual = xs[:, 1:, 0] - (xs[:, :-1, 4:7] * f).sum(-1)
    w = np.exp2(-np.arange(124, -1, -1) / 20) * valid
    sigma = np.sqrt(
        (20 * stats["pooled_scale"] ** 2 + (w * residual**2).sum(-1)) / (20 + w.sum(-1))
    )
    history = {
        "stock": xs,
        "stock_observed": masks,
        "stock_age": _age(xm).transpose(1, 0, 2),
        "market": cs,
        "market_observed": cm,
        "market_age": _age(cm),
        "facts": np.zeros((names, 4)),
        "facts_observed": np.zeros((names, 4), bool),
        "facts_age": np.full((names, 4), 999.0),
        "beta": beta,
        "scale": sigma,
        "present": np.ones(names, bool),
        "counts": support,
        "fit_assets": np.ones(names, bool),
        "issuer_group": np.arange(names),
        "lead": np.asarray(0.0),
    }
    z = (c[-64:-1, :3] - np.asarray(stats["factor_center"])) / np.asarray(stats["factor_scale"])
    okay = np.isfinite(z).all(-1)
    spectrum = (
        np.linalg.eigvalsh(np.cov(z[okay], rowvar=False)) if okay.sum() >= 50 else np.zeros(3)
    )
    eligible = bool(spectrum.min() >= 0.10 and support[0] >= 202)
    return history, eligible


@torch.no_grad()
def readout(model, histories, *, classical=False):
    if classical:
        return {key: np.stack([h[key] for h in histories]) for key in ("beta", "scale")}
    batch = tensor_batch({k: np.stack([h[k] for h in histories]) for k in histories[0]})
    model.eval()
    state = model.encode(batch)
    return {key: state[key].cpu().numpy() for key in ("beta", "scale")}


def trajectory(model, stats, seed, world, *, anchors=5, classical=False):
    arrays = histories(stats, seed, world, days=312 + anchors)
    before, after, allowed = [], [], []
    for t in range(312, 312 + anchors):
        a, oka = at_history(stats, arrays, t - 60)
        b, okb = at_history(stats, arrays, t)
        before.append(a)
        after.append(b)
        allowed.append(oka and okb)
    a, b = readout(model, before, classical=classical), readout(model, after, classical=classical)
    return physical_change(a, b), np.asarray(allowed)


def constructed(
    model,
    stats,
    *,
    calibration_worlds=256,
    test_worlds=256,
    anchors=5,
    classical=False,
    seed=61113201,
):
    """Fresh paired worlds; null covariance includes overlap, peers and the frozen neural map."""
    calibration, masks = [], []
    for e in range(calibration_worlds):
        values, ok = trajectory(
            model, stats, seed + e, "stable", anchors=anchors, classical=classical
        )
        calibration.append(values["specific"])
        masks.append(ok)
    calibration, masks = np.asarray(calibration), np.asarray(masks)
    # One fixed empirical covariance under the predeclared stable t-tail mechanism.
    center = calibration[masks].mean(0)
    covariance = np.cov(calibration[masks].T) + np.eye(3) * 1e-8
    inverse = np.linalg.inv(covariance)

    def score(delta):
        d = delta - center
        return np.einsum("...i,ij,...j->...", d, inverse, d)

    scores = score(calibration)
    threshold = float(np.quantile(scores[:, 0][masks[:, 0]], 0.95, method="higher"))
    # Episode threshold is calibrated separately from the single-anchor budget.
    episode_scores = np.sort(scores, axis=1)[:, -3]
    episode_threshold = float(np.quantile(episode_scores[masks.all(-1)], 0.95, method="higher"))
    result = {}
    for world in WORLDS:
        n, hits, episode_hits, scale_changes, common_changes = 0, 0, 0, [], []
        eligible_episodes = 0
        for e in range(test_worlds):
            v, ok = trajectory(
                model, stats, seed + 100000 + e, world, anchors=anchors, classical=classical
            )
            s = score(v["specific"])
            n += int(ok[0])
            hits += int(ok[0] and s[0] > threshold)
            eligible_episodes += int(ok.all())
            episode_hits += int(bool(episodes(s > episode_threshold, ok)))
            scale_changes.append(float(v["log_scale_change"][-1]))
            common_changes.append(float(np.linalg.norm(v["common"][-1])))
        interval = wilson(hits, n)
        result[world] = {
            "eligible": n,
            "alerts": hits,
            "rate": hits / n if n else None,
            "wilson95": interval,
            "eligible_share": n / test_worlds,
            "eligible_episodes": eligible_episodes,
            "episodes": episode_hits,
            "episode_rate": episode_hits / eligible_episodes if eligible_episodes else None,
            "median_log_scale_change": float(np.median(scale_changes)),
            "median_common_beta_change_norm": float(np.median(common_changes)),
        }
    volatility = result["market_volatility"]
    planted = result["issuer_slope"]
    gate = bool(
        volatility["wilson95"]
        and volatility["wilson95"][1] <= 0.075
        and planted["eligible_share"] >= 0.80
        and planted["rate"] >= 0.70
    )
    return {
        "worlds": result,
        "single_anchor_threshold": threshold,
        "episode_threshold": episode_threshold,
        "calibration_worlds": calibration_worlds,
        "test_worlds_per_mechanism": test_worlds,
        "anchors_per_world": anchors,
        "old_new_distance_sessions": 60,
        "calibration_seed": seed,
        "evaluation_seed": seed + 100000,
        "physical_null_covariance": covariance.tolist(),
        "specific_gate_passed": gate,
        "scope": (
            "constructed actual-model falsifier with overlapping histories, t7 noise, "
            "autoregressive volatility and separate 3-of-5 episodes; five anchors do not "
            "estimate long-run episodes per issuer-year or independently validate economic change"
        ),
    }
