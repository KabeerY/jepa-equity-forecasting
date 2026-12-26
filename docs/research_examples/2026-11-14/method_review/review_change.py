"""Matched extra prehistory, physical readout decomposition, and a known-mechanism oracle."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from worldline_models.company_features_v3 import _loadings
from worldline_models.company_response_v3_1.campaign import load_model
from worldline_models.company_response_v3_1.detector import (
    at_history,
    histories,
    readout,
    wilson,
)


HERE = Path(__file__).resolve().parent
RUN = HERE.parents[3] / "artifacts/research/company_response_v3_1_2026-11-13_v1"
SEED = 61115201
PREFIX, DAYS, BOUNDARY = 252, 317, 256
ARMS = ("K", "EMA", "FIXED")
TEST_WORLDS = ("stable", "issuer_slope", "market_volatility")


def paired_history(stats, seed, world):
    """Prepend independent history to the original realization, conditional on its initial volatility."""
    rng = np.random.default_rng(seed)
    units = np.asarray(stats["factor_scale"])
    center = np.asarray(stats["factor_center"])
    f = rng.normal(size=(DAYS, 3)) * units
    vol = np.zeros(DAYS)
    for t in range(1, DAYS):
        vol[t] = 0.9 * vol[t - 1] + rng.normal(0, 0.08)
    beta = rng.normal(0, 0.4, (8, 3)) + [1, 0, 0]
    noise = rng.standard_t(7, (DAYS, 8)) * np.sqrt(5 / 7)
    if world == "market_volatility":
        f[BOUNDARY:, 0] *= 2
    r = (
        np.einsum("tf,nf->tn", f, beta)
        + stats["pooled_scale"] * 0.65 * np.exp(vol[:, None]) * noise
    )
    if world == "issuer_slope":
        r[BOUNDARY:, 0] += 0.45 * f[BOUNDARY:, 0]
    prefix_rng = np.random.default_rng([seed, 1114])
    earlier_f = prefix_rng.normal(size=(PREFIX, 3)) * units
    earlier_vol = np.zeros(PREFIX + 1)
    for t in reversed(range(PREFIX)):
        earlier_vol[t] = 0.9 * earlier_vol[t + 1] + prefix_rng.normal(0, 0.08)
    earlier_r = earlier_f @ beta.T + stats["pooled_scale"] * 0.65 * np.exp(
        earlier_vol[:-1, None]
    ) * prefix_rng.standard_t(7, (PREFIX, 8)) * np.sqrt(5 / 7)
    f, r = np.vstack([earlier_f, f]), np.vstack([earlier_r, r])
    load, counts = _loadings(r, f + center)
    vol20 = pd.DataFrame(r).rolling(20).std(ddof=0).to_numpy()
    level = np.vstack([np.zeros((1, 8)), np.log1p(r).cumsum(0)])
    high = pd.DataFrame(level).rolling(61).max().to_numpy()[1:]
    drawdown = np.expm1(level[1:] - high)
    market = np.c_[f + center, pd.DataFrame(f).rolling(20).std(ddof=0).to_numpy()]
    stock = np.concatenate(
        [np.stack([r, vol20, 0.01 + 2 * abs(r), drawdown], -1), load], -1
    )
    # The raw returns and the final measured betas at both issues are identical.
    short = stock.copy()
    short[: PREFIX + 251, :, 4:] = np.nan
    return {"short": (short, market, counts), "mature": (stock, market, counts)}


def fresh_slope(arrays, issue):
    """A feasible 60-day response estimate with the original 5% diagonal penalty."""
    stock, market, _ = arrays
    x, y = market[issue - 60 : issue, :3], stock[issue - 60 : issue, :, 0]
    x, y = x - x.mean(0), y - y.mean(0)
    gram = x.T @ x
    return np.linalg.solve(gram + 0.05 * np.diag(np.diag(gram)), x.T @ y).T


def specific(new, old):
    d = new - old
    return d[:, 0] - d[:, 1:].mean(1)


def measures(models, stats, arrays, anchors):
    both = []
    for key in ("short", "mature"):
        old, new = [], []
        for t in range(PREFIX + 312, PREFIX + 312 + anchors):
            h0, ok0 = at_history(stats, arrays[key], t - 60)
            h1, ok1 = at_history(stats, arrays[key], t)
            assert ok0 and ok1
            old.append(h0)
            new.append(h1)
        both += old + new
    # Both histories have identical returns and factors on the recent window.
    fast = [
        fresh_slope(arrays["mature"], t)
        for t in range(PREFIX + 312, PREFIX + 312 + anchors)
    ]
    values = {arm: readout(model, both)["beta"] for arm, model in models.items()}
    rolling = np.stack([h["beta"] for h in both])
    values["ROLLING252"] = rolling
    result = {}
    for j, clock in enumerate(("short", "mature")):
        i = 2 * j * anchors
        base = rolling[i : i + anchors]
        row = {
            arm: specific(v[i + anchors : i + 2 * anchors], v[i : i + anchors])
            for arm, v in values.items()
        }
        row["RECENT60"] = specific(np.stack(fast), base)
        for arm in models:
            row[arm + "_correction"] = row[arm] - row["ROLLING252"]
        result[clock] = row
    return result


def geometry(samples):
    center = samples.reshape(-1, 3).mean(0)
    covariance = np.cov(samples.reshape(-1, 3).T) + np.eye(3) * 1e-8
    inv = np.linalg.inv(covariance)

    def statistic(rows):
        diff = rows - center
        return np.einsum("...i,ij,...j->...", diff, inv, diff)

    threshold = np.quantile(statistic(samples[:, 0]), 0.95, method="higher")
    return center, covariance, threshold, statistic


def oracle(stats, n=8192):
    """Integrate the exact Student-t log likelihood ratio over random factors and scales."""

    def statistics(seed, n):
        rng = np.random.default_rng(seed)
        f = rng.normal(0, stats["factor_scale"][0], (n, 56))
        # Exact marginal at index 255 under the original zero-initialized Gaussian AR(1).
        v = rng.normal(0, 0.08 * np.sqrt((1 - 0.9 ** (2 * 255)) / (1 - 0.9**2)), n)
        sigma = np.empty_like(f)
        for t in range(56):
            v = 0.9 * v + rng.normal(0, 0.08, n)
            sigma[:, t] = 0.65 * stats["pooled_scale"] * np.exp(v)
        shift = 0.45 * f / sigma
        noise = rng.standard_t(7, f.shape) * np.sqrt(5 / 7)

        def ratio(standardized_residual):
            x = standardized_residual
            return 4 * (np.log1p(x * x / 5) - np.log1p((x - shift) ** 2 / 5)).sum(1)

        return ratio(noise), ratio(noise + shift)

    cal, _ = statistics(731114, n)
    null, alt = statistics(731115, n)
    threshold = float(np.quantile(cal, 0.95, method="higher"))
    out = {"worlds_per_split": n, "calibration_threshold": threshold}
    for name, vals in (("stable", null), ("issuer_slope", alt)):
        hits = int((vals > threshold).sum())
        out[name] = {"count": hits, "rate": hits / n, "wilson95": wilson(hits, n)}
    return out


def run():
    manifest = json.loads((RUN / "inputs_final/manifest.json").read_text())
    stats = manifest["stats"]
    data = SimpleNamespace(stats=stats, version_hash=manifest["contract_hash"])
    models = {a: load_model(data, RUN / "fits" / a / "seed_61111")[0] for a in ARMS}
    for seed in range(61112, 61116):
        models[f"EMA_{seed}"] = load_model(data, RUN / "fits" / "EMA" / f"seed_{seed}")[
            0
        ]
    reference = {
        a: json.loads((RUN / f"falsifiers/{a}.json").read_text())
        for a in (*ARMS, "ROLLING252")
    }
    for world in TEST_WORLDS:
        arrays = paired_history(stats, SEED, world)
        original = histories(stats, SEED, world, days=DAYS)
        for anchor in (252, 312, 316):
            h0, _ = at_history(stats, original, anchor)
            h1, _ = at_history(stats, arrays["short"], PREFIX + anchor)
            for key in h0:
                np.testing.assert_allclose(
                    h0[key], h1[key], rtol=1e-7, atol=1e-9, err_msg=key
                )
    probe = paired_history(stats, SEED, "stable")
    support = {}
    for clock, arrays in probe.items():
        support[clock] = [
            int(
                at_history(stats, arrays, PREFIX + t)[0]["stock_observed"][
                    0, :, 4
                ].sum()
            )
            for t in (252, 312)
        ]
    rows = {}
    for split, seed, worlds, anchors in (
        ("cal", SEED, ("stable",), 5),
        ("test", SEED + 100000, TEST_WORLDS, 1),
    ):
        for world in worlds:
            tmp = [
                measures(models, stats, paired_history(stats, seed + i, world), anchors)
                for i in range(256)
            ]
            rows[split, world] = {
                clock: {a: np.stack([r[clock][a] for r in tmp]) for a in tmp[0][clock]}
                for clock in tmp[0]
            }
            print(split, world, flush=True)
    report = {"rolling_feature_days": support, "oracle": oracle(stats), "clock": {}}
    for clock in ("short", "mature"):
        by_arm = {}
        for a, cal in rows["cal", "stable"][clock].items():
            center, cov, threshold, stat = geometry(cal)
            ans = {
                "threshold": float(threshold),
                "stable_sd": np.sqrt(np.diag(cov)).tolist(),
                "center": center.tolist(),
            }
            for world in TEST_WORLDS:
                vals = rows["test", world][clock][a][:, 0]
                hits = int((stat(vals) > threshold).sum())
                ans[world] = {
                    "count": hits,
                    "rate": hits / 256,
                    "wilson95": wilson(hits, 256),
                }
                if clock == "short" and a in reference:
                    assert hits == reference[a]["worlds"][world]["alerts"], (
                        a,
                        world,
                        hits,
                    )
            paired = (
                rows["test", "issuer_slope"][clock][a]
                - rows["test", "stable"][clock][a]
            )[:, 0, 0]
            ans["paired_equity_shift_mean"] = float(paired.mean())
            ans["paired_equity_shift_median"] = float(np.median(paired))
            by_arm[a] = ans
        report["clock"][clock] = by_arm
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = run()
    (HERE / "change_review.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
