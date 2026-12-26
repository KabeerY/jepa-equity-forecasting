"""Fixed exploratory protocol for matched-marginal portfolio risk forecasts.

Reads an existing frozen local price file. No download, trade, neural training,
parameter tuning, or operational checkpoint write. See the recorded protocol
for cutoff, target, universe limitations, and uncertainty assumptions.
"""

from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import norm, rankdata


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
CONFIG_PATH = PROJECT / "config/research/etf_dependence_protocol.json"
CONFIG = json.loads(CONFIG_PATH.read_text())


def crps(scenarios, outcome):
    """Exact CRPS of the finite empirical forecast law, one column per query."""
    n = len(scenarios)
    ordered = np.sort(scenarios, axis=0)
    pair_term = ((2 * np.arange(1, n + 1) - n - 1)[:, None] * ordered).sum(axis=0) / n**2
    return np.mean(np.abs(scenarios - outcome), axis=0) - pair_term


def query_bank(assets):
    n = len(assets)
    names = list(assets)
    weights = [row for row in np.eye(n)]
    weights.append(np.ones(n) / n)
    names.append("equal_weight_all")
    balanced = np.zeros(n)
    balanced[assets.index("SPY")], balanced[assets.index("TLT")] = .6, .4
    weights.append(balanced)
    names.append("SPY_TLT_60_40")
    equity = np.zeros(n)
    for asset in ["SPY", "QQQ", "IWM"]:
        equity[assets.index(asset)] = 1 / 3
    weights.append(equity)
    names.append("equity_three")
    rng = np.random.default_rng(CONFIG["query_seed"])
    for i, weight in enumerate(rng.dirichlet(np.ones(n), size=16)):
        weights.append(weight)
        names.append(f"random_basket_{i:02d}")
    return names, np.asarray(weights)


def evaluate(scenarios, actual, weights, n_assets):
    draws = scenarios @ weights.T
    outcome = actual @ weights.T
    scores = crps(draws, outcome)
    losses = -draws[:, n_assets:]
    actual_losses = -outcome[n_assets:]
    p1 = np.mean(losses > .01, axis=0)
    p3 = np.mean(losses > .03, axis=0)
    event1, event3 = actual_losses > .01, actual_losses > .03
    excess_pred = np.maximum(losses - .01, 0).mean(axis=0)
    excess_actual = np.maximum(actual_losses - .01, 0)
    return {
        "basket_crps": float(np.mean(scores[n_assets:])),
        "single_asset_crps": float(np.mean(scores[:n_assets])),
        "basket_brier_1pct": float(np.mean((p1 - event1)**2)),
        "basket_brier_3pct": float(np.mean((p3 - event3)**2)),
        "excess_loss_1pct_mse": float(np.mean((excess_pred - excess_actual)**2)),
        "predicted_loss_1pct_frequency": float(np.mean(p1)),
        "realized_loss_1pct_frequency": float(np.mean(event1)),
        "predicted_loss_3pct_frequency": float(np.mean(p3)),
        "realized_loss_3pct_frequency": float(np.mean(event3)),
    }


def mean_dict(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def block_interval(values, block, seed, draws=2000):
    rng = np.random.default_rng(seed)
    n = len(values)
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block))))
    indices = ((starts[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    estimates = values[indices].mean(axis=1)
    return {"mean_difference": float(values.mean()), "lower_95": float(np.quantile(estimates, .025)),
            "upper_95": float(np.quantile(estimates, .975)), "origins": n, "block_origins": block}


def main():
    path = PROJECT / CONFIG["source"]
    assets = CONFIG["universe"]
    raw = pd.read_parquet(path)
    selected = raw[raw.ticker.isin(assets)].copy()
    assert not selected.duplicated(["date", "ticker"]).any()
    panel = selected.pivot(index="date", columns="ticker", values="adj_close").sort_index()[assets]
    assert panel.notna().all().all(), "No silent intersection or imputation permitted in this probe"
    assert (panel > 0).all().all()
    dates = pd.DatetimeIndex(panel.index)
    prices = panel.to_numpy(dtype=float)
    returns = np.diff(np.log(prices), axis=0)
    warmup = CONFIG["variance_initialization_sessions"]
    lookback, horizon = CONFIG["lookback_sessions"], CONFIG["future_horizon_sessions"]
    decay = .5 ** (1 / CONFIG["ewma_half_life_sessions"])
    before = np.full_like(returns, np.nan)
    variance = np.mean(returns[:warmup]**2, axis=0)
    after = np.full_like(returns, np.nan)
    for index in range(warmup, len(returns)):
        before[index] = variance
        variance = decay * variance + (1 - decay) * returns[index]**2
        after[index] = variance
    standardized = returns / np.sqrt(np.maximum(before, 1e-12))
    names, weights = query_bank(assets)
    assert np.allclose(weights.sum(axis=1), 1) and (weights >= 0).all()
    records = []
    marginal_error = 0.
    previous_target_end = None
    for origin in range(warmup + lookback, len(prices) - horizon, CONFIG["origin_stride_sessions"]):
        # return[index] covers prices[index] -> prices[index + 1]. The last
        # historical block ends at prices[origin]; target starts thereafter.
        assert origin - lookback >= warmup
        assert previous_target_end is None or origin >= previous_target_end
        previous_target_end = origin + horizon
        past = returns[origin - lookback:origin]
        residual_past = standardized[origin - lookback:origin]
        historical = np.expm1(sliding_window_view(past, horizon, axis=0).sum(axis=-1))
        filtered = np.expm1(sliding_window_view(residual_past, horizon, axis=0).sum(axis=-1)
                             * np.sqrt(after[origin - 1]))
        actual = np.expm1(returns[origin:origin + horizon].sum(axis=0))
        n = len(filtered)
        assert n == lookback - horizon + 1
        sorted_marginals = np.sort(filtered, axis=0)
        ranks = np.stack([rankdata(filtered[:, j], method="average") for j in range(len(assets))], axis=1)
        normal_scores = norm.ppf((ranks - .5) / n)
        correlation = np.corrcoef(normal_scores, rowvar=False)
        shrink = CONFIG["copula_correlation_shrinkage"]
        correlation = (1 - shrink) * correlation + shrink * np.eye(len(assets))
        chol = np.linalg.cholesky(correlation)
        model_metrics = OrderedDict(
            historical_joint=evaluate(historical, actual, weights, len(assets)),
            scaled_joint=evaluate(filtered, actual, weights, len(assets)),
        )
        independent_scores, gaussian_scores = [], []
        for seed in CONFIG["coupling_random_seeds"]:
            # Reproducible per-origin draws; every reordering preserves each
            # empirical marginal exactly, including its sample size.
            rng = np.random.default_rng(np.random.SeedSequence([seed, origin]))
            independent = np.stack([filtered[rng.permutation(n), j] for j in range(len(assets))], axis=1)
            normal_draws = rng.standard_normal((n, len(assets))) @ chol.T
            gaussian = np.empty_like(filtered)
            for j in range(len(assets)):
                gaussian[np.argsort(normal_draws[:, j]), j] = sorted_marginals[:, j]
            for draws in [independent, gaussian]:
                assert np.array_equal(np.sort(draws, axis=0), sorted_marginals)
            independent_scores.append(evaluate(independent, actual, weights, len(assets)))
            gaussian_scores.append(evaluate(gaussian, actual, weights, len(assets)))
        model_metrics["scaled_gaussian_copula"] = mean_dict(gaussian_scores)
        model_metrics["scaled_independent"] = mean_dict(independent_scores)
        for model, metrics in model_metrics.items():
            if model.startswith("scaled_"):
                marginal_error = max(marginal_error, abs(metrics["single_asset_crps"] - model_metrics["scaled_joint"]["single_asset_crps"]))
            records.append({"origin": dates[origin].date().isoformat(),
                            "target_start": dates[origin + 1].date().isoformat(),
                            "target_end": dates[origin + horizon].date().isoformat(),
                            "model": model, **metrics})
    assert marginal_error < 1e-12
    frame = pd.DataFrame(records)
    frame.to_csv(HERE / "etf_dependence_origin_scores.csv", index=False)
    year = pd.to_datetime(frame.origin).dt.year
    periods = {"all": np.ones(len(frame), dtype=bool), "2010-2021": year <= 2021,
               "2022-2023": year.between(2022, 2023), "2024-2026": year >= 2024}
    metrics = list(model_metrics["scaled_joint"])
    summaries, contrasts = {}, {}
    for label, mask in periods.items():
        subset = frame[mask]
        summaries[label] = {"origins": int(subset.origin.nunique()),
                            "models": subset.groupby("model")[metrics].mean().to_dict(orient="index")}
        wide = subset.pivot(index="origin", columns="model", values="basket_crps").sort_index()
        contrasts[label] = {}
        for first, second in [("scaled_joint", "historical_joint"),
                              ("scaled_independent", "scaled_joint"),
                              ("scaled_gaussian_copula", "scaled_joint")]:
            diff = (wide[first] - wide[second]).to_numpy()
            contrasts[label][f"{first}_minus_{second}"] = [block_interval(diff, length, CONFIG["query_seed"]) for length in [10, 20, 40]]
    report = {
        "evidence_type": "exploratory_historical_named_fund_baseline_probe",
        "protocol": CONFIG,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
        "source_rows": len(raw), "common_price_sessions": len(panel),
        "common_price_start": dates[0].date().isoformat(), "common_price_end": dates[-1].date().isoformat(),
        "retrieved_at_values": sorted(str(v) for v in selected.retrieved_at.unique()),
        "issuance_start": frame.origin.min(), "issuance_end": frame.origin.max(),
        "origins": int(frame.origin.nunique()), "scenarios_per_origin": lookback - horizon + 1,
        "query_names": names, "query_weights": weights.tolist(),
        "matched_marginal_max_crps_difference": marginal_error,
        "summaries": summaries, "paired_crps_contrasts": contrasts,
        "limitations": [
            "Exploratory historical result on a named surviving-fund convenience panel.",
            "Historical vendor availability, adjusted-price revisions, and exchange calendar not independently validated.",
            "Non-overlapping targets do not make forecast errors independent; bootstrap still assumes usable block resampling.",
            "The query bank is evaluation-only here; no representation was trained, so this is not learned-query transfer.",
            "No graph, JEPA, latent width, or trading-performance claim is tested.",
            "A fixed simple Gaussian copula is one dependence control, not every factor/copula alternative.",
        ],
    }
    (HERE / "etf_dependence_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"origins":report["origins"], "issuance_start":report["issuance_start"],
                      "issuance_end":report["issuance_end"], "max_marginal_error":marginal_error,
                      "summaries":summaries,
                      "all_contrasts_block20":{k:v[1] for k,v in contrasts["all"].items()}}, indent=2))


if __name__ == "__main__":
    main()
