"""Evaluate fixed signed questions on the previously studied scenario laws."""

import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import norm, rankdata

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
PROJECT = PARENT.parents[2]


def readout(relative):
    local = PARENT / relative
    return local if local.is_file() else PROJECT / "experiments/results/E03/readout_1" / relative


PROTOCOL_PATH = readout("query_challenges/protocol.json")
PROTOCOL = json.loads(PROTOCOL_PATH.read_text())
PREVIOUS = json.loads(readout("etf_dependence_results.json").read_text())
CONFIG = PREVIOUS["protocol"]
spec = importlib.util.spec_from_file_location("original_probe", PARENT / "etf_dependence_probe.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


def main():
    source = PROJECT / CONFIG["source"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == PREVIOUS["source_sha256"]
    raw = pd.read_parquet(source)
    assets = CONFIG["universe"]
    selected = raw[raw.ticker.isin(assets)]
    assert not selected.duplicated(["date", "ticker"]).any()
    panel = selected.pivot(index="date", columns="ticker", values="adj_close").sort_index()[assets]
    assert panel.notna().all().all() and (panel > 0).all().all()
    dates = pd.DatetimeIndex(panel.index)
    prices = panel.to_numpy(dtype=float)
    returns = np.diff(np.log(prices), axis=0)
    warmup, lookback = CONFIG["variance_initialization_sessions"], CONFIG["lookback_sessions"]
    horizon = CONFIG["future_horizon_sessions"]
    decay = .5 ** (1 / CONFIG["ewma_half_life_sessions"])
    before, after = np.full_like(returns, np.nan), np.full_like(returns, np.nan)
    variance = np.mean(returns[:warmup] ** 2, axis=0)
    for index in range(warmup, len(returns)):
        before[index] = variance
        variance = decay * variance + (1 - decay) * returns[index] ** 2
        after[index] = variance
    standardized = returns / np.sqrt(np.maximum(before, 1e-12))
    spreads, spread_names = [], []
    for i, j in itertools.combinations(range(len(assets)), 2):
        w = np.zeros(len(assets))
        w[i], w[j] = .5, -.5
        spreads.append(w)
        spread_names.append(f"half_{assets[i]}_minus_half_{assets[j]}")
    banks = {"long_only": np.asarray(PREVIOUS["query_weights"])[len(assets):],
             "pair_spreads": np.asarray(spreads)}
    for weights in banks.values():
        assert np.allclose(np.abs(weights).sum(axis=1), 1)
    assert np.allclose(banks["pair_spreads"].sum(axis=1), 0)
    records, max_marginal_difference = [], 0.
    previous_end = None
    for origin in range(warmup + lookback, len(prices) - horizon, CONFIG["origin_stride_sessions"]):
        assert previous_end is None or origin >= previous_end
        previous_end = origin + horizon
        residual = standardized[origin - lookback:origin]
        scenarios = np.expm1(sliding_window_view(residual, horizon, axis=0).sum(axis=-1)
                            * np.sqrt(after[origin - 1]))
        actual = np.expm1(returns[origin:origin + horizon].sum(axis=0))
        # Independently check endpoint arithmetic, including signed questions.
        endpoint_actual = prices[origin + horizon] / prices[origin] - 1
        assert np.allclose(actual, endpoint_actual, atol=1e-12)
        n = len(scenarios)
        ordered = np.sort(scenarios, axis=0)
        normal_scores = norm.ppf((np.stack([rankdata(scenarios[:, j]) for j in range(len(assets))], axis=1) - .5) / n)
        correlation = np.corrcoef(normal_scores, rowvar=False)
        shrink = CONFIG["copula_correlation_shrinkage"]
        matrices = {"full_gaussian": (1 - shrink) * correlation + shrink * np.eye(len(assets))}
        eigenvalues, eigenvectors = np.linalg.eigh(correlation)
        for rank in [1, 2, 4]:
            loadings = eigenvectors[:, -rank:] * np.sqrt(np.maximum(eigenvalues[-rank:], 0))
            common = loadings @ loadings.T
            specific = 1 - np.diag(common)
            assert specific.min() >= -1e-10
            matrices[f"rank_{rank}"] = (1 - shrink) * (common + np.diag(np.maximum(specific, 0))) + shrink * np.eye(len(assets))
        factors = {name: np.linalg.cholesky(matrix) for name, matrix in matrices.items()}
        forecasts = {name: [] for name in PROTOCOL["models"]}
        forecasts["scaled_joint"].append(scenarios)
        for seed in CONFIG["coupling_random_seeds"]:
            rng = np.random.default_rng(np.random.SeedSequence([seed, origin]))
            independent = np.stack([scenarios[rng.permutation(n), j] for j in range(len(assets))], axis=1)
            forecasts["independent"].append(independent)
            base = rng.standard_normal((n, len(assets)))
            for name, factor in factors.items():
                scores = base @ factor.T
                coupled = np.empty_like(scenarios)
                for j in range(len(assets)):
                    coupled[np.argsort(scores[:, j]), j] = ordered[:, j]
                forecasts[name].append(coupled)
        marginal_reference = original.crps(scenarios, actual)
        for model, draws_list in forecasts.items():
            for draws in draws_list:
                assert np.array_equal(np.sort(draws, axis=0), ordered)
                max_marginal_difference = max(max_marginal_difference, float(np.abs(original.crps(draws, actual) - marginal_reference).max()))
            for family, weights in banks.items():
                outcome = actual @ weights.T
                metrics = []
                for draws in draws_list:
                    projected = draws @ weights.T
                    metrics.append({"crps": float(original.crps(projected, outcome).mean()),
                                    "predicted_second_moment": float(np.mean(projected ** 2)),
                                    "realized_second_moment": float(np.mean(outcome ** 2))})
                records.append({"origin": str(dates[origin].date()), "target_end": str(dates[origin + horizon].date()),
                                "model": model, "family": family, **original.mean_dict(metrics)})
    frame = pd.DataFrame(records)
    old_factor = pd.read_csv(readout("whole_system/factor_copula_origin_scores.csv"))
    old_original = pd.read_csv(readout("etf_dependence_origin_scores.csv"))
    reproduction_errors = {}
    for model in PROTOCOL["models"]:
        if model in {"scaled_joint", "independent"}:
            previous_name = "scaled_joint" if model == "scaled_joint" else "scaled_independent"
            prior = old_original[old_original.model == previous_name].set_index("origin").basket_crps
        else:
            prior = old_factor[old_factor.model == model].set_index("origin").basket_crps
        repeated = frame[(frame.model == model) & (frame.family == "long_only")].set_index("origin").crps
        assert list(prior.index) == list(repeated.index)
        error = float(np.abs(prior - repeated).max())
        assert error < 1e-12
        reproduction_errors[model] = error
    assert max_marginal_difference < 1e-12
    frame.to_csv(HERE / "origin_scores.csv", index=False)
    years = pd.to_datetime(frame.origin).dt.year
    periods = {"all": np.ones(len(frame), dtype=bool), "2010-2021": years <= 2021,
               "2022-2023": years.between(2022, 2023), "2024-2026": years >= 2024}
    summaries, contrasts = {}, {}
    for period, mask in periods.items():
        summaries[period], contrasts[period] = {}, {}
        for family in banks:
            rows = frame[mask & (frame.family == family)]
            summaries[period][family] = {"origins": int(rows.origin.nunique()), "models": rows.groupby("model")[["crps", "predicted_second_moment", "realized_second_moment"]].mean().to_dict(orient="index")}
            wide = rows.pivot(index="origin", columns="model", values="crps").sort_index()
            contrasts[period][family] = {name: [original.block_interval((wide[name] - wide.full_gaussian).to_numpy(), b, CONFIG["query_seed"]) for b in [10, 20, 40]] for name in PROTOCOL["models"] if name != "full_gaussian"}
    report = {
        "evidence_type": "exploratory_query_family_extension",
        "protocol": PROTOCOL,
        "protocol_sha256": hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest(),
        "source_sha256": PREVIOUS["source_sha256"],
        "parent_protocol_sha256": PREVIOUS["protocol_sha256"],
        "query_names": {"long_only": PREVIOUS["query_names"][len(assets):], "pair_spreads": spread_names},
        "query_weights": {k: v.tolist() for k, v in banks.items()},
        "verification": {"maximum_single_asset_crps_difference": max_marginal_difference, "per_model_long_only_reproduction_errors": reproduction_errors, "origins": int(frame.origin.nunique()), "query_families": {k: len(v) for k, v in banks.items()}, "mature_nonoverlapping_targets_and_direct_price_ratio_check": "passed"},
        "summaries": summaries, "paired_crps_contrasts": contrasts,
        "limitations": PREVIOUS["limitations"] + PROTOCOL["boundaries"],
    }
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"verification": report["verification"], "all": summaries["all"], "all_spread_contrasts_block20": {k: v[1] for k, v in contrasts["all"]["pair_spreads"].items()}}, indent=2))


if __name__ == "__main__":
    main()
