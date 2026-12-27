"""Exploratory low-rank dependence control; does not change the parent probe."""

import hashlib
import importlib.util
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


PROTOCOL_PATH = readout("whole_system/factor_copula_protocol.json")
PROTOCOL = json.loads(PROTOCOL_PATH.read_text())
PARENT_RESULT = json.loads(readout("etf_dependence_results.json").read_text())
CONFIG = PARENT_RESULT["protocol"]
spec = importlib.util.spec_from_file_location("parent_probe", PARENT / "etf_dependence_probe.py")
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)


def main():
    path = PROJECT / CONFIG["source"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PARENT_RESULT["source_sha256"]
    raw = pd.read_parquet(path)
    assets = CONFIG["universe"]
    selected = raw[raw.ticker.isin(assets)]
    assert not selected.duplicated(["date", "ticker"]).any()
    panel = selected.pivot(index="date", columns="ticker", values="adj_close").sort_index()[assets]
    assert panel.notna().all().all() and (panel > 0).all().all()
    dates = pd.DatetimeIndex(panel.index)
    prices = panel.to_numpy(dtype=float)
    returns = np.diff(np.log(prices), axis=0)
    warmup = CONFIG["variance_initialization_sessions"]
    lookback, horizon = CONFIG["lookback_sessions"], CONFIG["future_horizon_sessions"]
    decay = .5 ** (1 / CONFIG["ewma_half_life_sessions"])
    before, after = np.full_like(returns, np.nan), np.full_like(returns, np.nan)
    variance = np.mean(returns[:warmup] ** 2, axis=0)
    for index in range(warmup, len(returns)):
        before[index] = variance
        variance = decay * variance + (1 - decay) * returns[index] ** 2
        after[index] = variance
    standardized = returns / np.sqrt(np.maximum(before, 1e-12))
    weights = np.asarray(PARENT_RESULT["query_weights"])
    records = []
    minimum_eigenvalue, maximum_marginal_error = 1., 0.
    for origin in range(warmup + lookback, len(prices) - horizon, CONFIG["origin_stride_sessions"]):
        residuals = standardized[origin - lookback:origin]
        scenarios = np.expm1(sliding_window_view(residuals, horizon, axis=0).sum(axis=-1)
                             * np.sqrt(after[origin - 1]))
        actual = np.expm1(returns[origin:origin + horizon].sum(axis=0))
        n = len(scenarios)
        sorted_marginals = np.sort(scenarios, axis=0)
        ranks = np.stack([rankdata(scenarios[:, j], method="average") for j in range(len(assets))], axis=1)
        scores = norm.ppf((ranks - .5) / n)
        correlation = np.corrcoef(scores, rowvar=False)
        shrink = CONFIG["copula_correlation_shrinkage"]
        matrices = {"full_gaussian": (1 - shrink) * correlation + shrink * np.eye(len(assets))}
        eigenvalues, eigenvectors = np.linalg.eigh(correlation)
        for rank in PROTOCOL["common_factor_ranks"]:
            loading = eigenvectors[:, -rank:] * np.sqrt(np.maximum(eigenvalues[-rank:], 0))
            common = loading @ loading.T
            specific = 1 - np.diag(common)
            assert specific.min() >= -1e-10
            matrix = common + np.diag(np.maximum(specific, 0))
            matrices[f"rank_{rank}"] = (1 - shrink) * matrix + shrink * np.eye(len(assets))
        factors = {}
        for name, matrix in matrices.items():
            assert np.allclose(np.diag(matrix), 1, atol=1e-12)
            minimum_eigenvalue = min(minimum_eigenvalue, float(np.linalg.eigvalsh(matrix).min()))
            factors[name] = np.linalg.cholesky(matrix)
        evaluations = {name: [] for name in matrices}
        marginal_reference = parent.evaluate(scenarios, actual, weights, len(assets))["single_asset_crps"]
        for seed in CONFIG["coupling_random_seeds"]:
            rng = np.random.default_rng(np.random.SeedSequence([seed, origin]))
            # Advance exactly as in the original independent-then-Gaussian protocol.
            for _ in assets:
                rng.permutation(n)
            common_draws = rng.standard_normal((n, len(assets)))
            for name, factor in factors.items():
                latent_draws = common_draws @ factor.T
                coupled = np.empty_like(scenarios)
                for j in range(len(assets)):
                    coupled[np.argsort(latent_draws[:, j]), j] = sorted_marginals[:, j]
                assert np.array_equal(np.sort(coupled, axis=0), sorted_marginals)
                metrics = parent.evaluate(coupled, actual, weights, len(assets))
                maximum_marginal_error = max(maximum_marginal_error, abs(metrics["single_asset_crps"] - marginal_reference))
                evaluations[name].append(metrics)
        for name, values in evaluations.items():
            records.append({"origin": str(dates[origin].date()), "model": name, **parent.mean_dict(values)})
    frame = pd.DataFrame(records)
    old = pd.read_csv(readout("etf_dependence_origin_scores.csv"))
    old = old[old.model == "scaled_gaussian_copula"].set_index("origin")
    repeated = frame[frame.model == "full_gaussian"].set_index("origin")
    assert list(repeated.index) == list(old.index)
    metric_columns = list(parent.mean_dict(values))
    reproduction_error = float(np.max(np.abs(repeated[metric_columns].to_numpy() - old[metric_columns].to_numpy())))
    assert reproduction_error < 1e-12 and maximum_marginal_error < 1e-12
    year = pd.to_datetime(frame.origin).dt.year
    periods = {"all": np.ones(len(frame), dtype=bool), "2010-2021": year <= 2021,
               "2022-2023": year.between(2022, 2023), "2024-2026": year >= 2024}
    summaries, contrasts = {}, {}
    for period, mask in periods.items():
        rows = frame[mask]
        summaries[period] = {"origins": int(rows.origin.nunique()), "models": rows.groupby("model")[metric_columns].mean().to_dict(orient="index")}
        wide = rows.pivot(index="origin", columns="model", values="basket_crps").sort_index()
        contrasts[period] = {}
        for rank in PROTOCOL["common_factor_ranks"]:
            differences = (wide[f"rank_{rank}"] - wide.full_gaussian).to_numpy()
            contrasts[period][f"rank_{rank}_minus_full"] = [parent.block_interval(differences, b, CONFIG["query_seed"]) for b in [10, 20, 40]]
    frame.to_csv(HERE / "factor_copula_origin_scores.csv", index=False)
    report = {
        "evidence_type": "exploratory_historical_dependence_rank_extension",
        "protocol": PROTOCOL,
        "protocol_sha256": hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest(),
        "parent_protocol_sha256": PARENT_RESULT["protocol_sha256"],
        "source_sha256": PARENT_RESULT["source_sha256"],
        "verification": {"full_copula_max_reproduction_error": reproduction_error, "max_single_asset_crps_difference": maximum_marginal_error, "minimum_correlation_eigenvalue": minimum_eigenvalue, "matched_origin_count": len(repeated)},
        "summaries": summaries,
        "paired_crps_contrasts": contrasts,
        "limitations": PARENT_RESULT["limitations"] + PROTOCOL["interpretation"],
    }
    (HERE / "factor_copula_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"verification": report["verification"], "all": summaries["all"], "later": summaries["2024-2026"], "all_crps_contrasts_block20": {k: v[1] for k, v in contrasts["all"].items()}}, indent=2))


if __name__ == "__main__":
    main()
