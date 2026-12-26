"""Bounded chronological statement-to-conference probe; no neural training.

Read the frozen protocol before interpreting results. Targets from the current
conference are used only for scoring after a prediction has been constructed.
The historical archive does not supply operational quote/delivery timestamps.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import openpyxl
from scipy.special import gammaln
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
OUT = ROOT / "artifacts/research/usmpd_response_probe_v1"
RESULTS = HERE / "results"
TARGETS = PROTOCOL["targets"]
MODELS = PROTOCOL["models"]
RECENCY = PROTOCOL["recency"]
N_INITIAL = 32


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load_data():
    source = ROOT / PROTOCOL["source"]
    assert digest(source) == PROTOCOL["source_sha256"]
    with (ROOT / PROTOCOL["index"]).open() as f:
        rows = [r for r in csv.DictReader(f)
                if r["scheduled_core_candidate"] == "True" and r["year"] != "2021"]
    assert len(rows) == 84
    assert sum(int(r["year"]) <= 2018 for r in rows) == N_INITIAL
    assert all(int(r["year"]) != 2021 for r in rows)
    assert [r["date"] for r in rows] == sorted(r["date"] for r in rows)
    book = openpyxl.load_workbook(source, data_only=True, read_only=False)
    st, pc = book["Statements"], book["Press Conferences"]
    sc = {c.value: c.column for c in st[1]}
    tc = {c.value: c.column for c in pc[1]}
    inputs, outcomes = [], []
    for row in rows:
        sr, pr = int(row["statement_source_row"]), int(row["press_source_row"])
        assert st.cell(sr, sc["Date"]).value.date().isoformat() == row["date"]
        assert pc.cell(pr, tc["Date"]).value.date().isoformat() == row["date"]
        assert datetime.fromisoformat(row["update_end_utc"]) <= datetime.fromisoformat(row["target_window_start_utc"])
        inputs.append([st.cell(sr, sc[c]).value for c in PROTOCOL["rate_update"] + TARGETS])
        outcomes.append([pc.cell(pr, tc[c]).value for c in TARGETS])
    book.close()
    x, y = np.asarray(inputs, dtype=float), np.asarray(outcomes, dtype=float)
    assert x.shape == (84, 10) and y.shape == (84, 5)
    assert np.isfinite(x).all() and np.isfinite(y).all(), "No unplanned missing-value imputation"
    scales = y[:N_INITIAL].std(axis=0, ddof=1)
    assert (scales > 1e-8).all()
    return rows, x, y / scales, scales


def weighted_standardize(x, current, w):
    if x.shape[1] == 0:
        return x, current
    avg = np.average(x, weights=w, axis=0)
    std = np.sqrt(np.average((x - avg) ** 2, weights=w, axis=0)).clip(1e-8)
    return (x - avg) / std, (current - avg) / std


def nig_predict(design, current, y, weights, precision):
    """Fractional-likelihood normal/inverse-gamma posterior predictive."""
    alpha = 2.0 + weights.sum() / 2.0
    if design.shape[1] == 0:
        mean, leverage = 0.0, 0.0
        beta = 1.0 + np.dot(weights, y * y) / 2.0
    else:
        post = np.diag(precision) + design.T @ (weights[:, None] * design)
        rhs = design.T @ (weights * y)
        coef = np.linalg.solve(post, rhs)
        mean = float(current @ coef)
        leverage = float(current @ np.linalg.solve(post, current))
        beta = 1.0 + (np.dot(weights, y * y) - rhs @ coef) / 2.0
    assert beta > 0 and leverage >= -1e-12
    return np.array([mean, np.sqrt(beta / alpha * (1.0 + leverage)), 2.0 * alpha])


def prefix_forecasts(x, y, n, recency):
    assert N_INITIAL <= n < len(y)
    weights = np.ones(n) if recency == "expanding" else 2.0 ** (-np.arange(n - 1, -1, -1) / 16.0)
    z, current = weighted_standardize(x[:n], x[n], weights)
    result = np.zeros((len(MODELS), len(TARGETS), 3))
    permutation = np.random.default_rng(20261004 + n).permutation(n)
    for j in range(len(TARGETS)):
        target = y[:n, j]
        for k, model in enumerate(MODELS):
            if model == "zero":
                result[k, j] = nig_predict(np.zeros((n, 0)), np.zeros(0), target, weights, np.zeros(0))
                continue
            cols = {"history_mean": [], "rate_scale_update": [],
                    "own_market_update": [5 + j], "rate_update": list(range(5)),
                    "all_declared_updates": list(range(10)),
                    "shuffled_rate_update": list(range(5))}[model]
            train = z[:, cols]
            if model == "shuffled_rate_update":
                train = train[permutation]
            train = np.column_stack([np.ones(n), train])
            query = np.r_[1.0, current[cols]]
            pred = nig_predict(train, query, target, weights, np.r_[0.1, np.full(len(cols), 16.0)])
            if model == "rate_scale_update":
                magnitude = np.log1p(np.mean(z[:, :5] ** 2, axis=1))
                query_magnitude = np.log1p(np.mean(current[:5] ** 2))
                avg = np.average(magnitude, weights=weights)
                centered = magnitude - avg
                response = np.log((target - pred[0]) ** 2 + 0.01)
                slope = np.dot(weights * centered, response) / (np.dot(weights, centered ** 2) + 16.0)
                # Stable computation of the historical mean variance multiplier.
                log_values = slope * centered
                offset = np.max(log_values)
                log_normalizer = offset + np.log(np.average(np.exp(log_values - offset), weights=weights))
                log_mult = np.clip(slope * (query_magnitude - avg) - log_normalizer, -np.log(4.0), np.log(4.0))
                pred[1] *= np.exp(0.5 * log_mult)
            result[k, j] = pred
    return result


def all_forecasts(x, y):
    return np.stack([np.stack([prefix_forecasts(x, y, n, r) for r in RECENCY])
                     for n in range(N_INITIAL, len(y))])


def score(pred, truth):
    mean, scale, df = pred[..., 0], pred[..., 1], pred[..., 2]
    y = truth[:, None, None, :]
    nll = -student_t.logpdf((y - mean) / scale, df) + np.log(scale)
    radius = student_t.ppf(0.9, df) * scale
    return {"nll": nll, "mse": (y - mean) ** 2,
            "coverage80": (np.abs(y - mean) <= radius).astype(float),
            "width80": 2.0 * radius}


def bootstrap_intervals(differences, years, length):
    rng = np.random.default_rng(20261004 + length)
    groups = [np.flatnonzero(years <= 2020), np.flatnonzero(years >= 2022)]
    sampled = []
    for group in groups:
        assert len(group)
        starts = rng.integers(0, len(group), size=(10000, int(np.ceil(len(group) / length))))
        local = ((starts[:, :, None] + np.arange(length)) % len(group)).reshape(10000, -1)[:, :len(group)]
        sampled.append(group[local])
    indices = np.concatenate(sampled, axis=1)
    return np.quantile(differences[indices].mean(axis=1), [0.025, 0.975], axis=0).T.tolist()


def checks(x, y, pred, scores):
    replay = all_forecasts(x, y)
    replay_error = float(np.max(np.abs(pred - replay)))
    assert replay_error == 0
    max_future_error = 0.0
    for n in (32, 47, 70, 83):
        changed_y, changed_x = y.copy(), x.copy()
        changed_y[n:] += 999.0
        changed_x[n + 1:] -= 777.0
        for ri, r in enumerate(RECENCY):
            delta = np.max(np.abs(prefix_forecasts(changed_x, changed_y, n, r) - pred[n - N_INITIAL, ri]))
            max_future_error = max(max_future_error, float(delta))
    assert max_future_error == 0
    # Independent precision-inverse and residual-plus-penalty posterior calculation.
    rng = np.random.default_rng(8824)
    design = np.column_stack([np.ones(20), rng.normal(size=(20, 3))])
    target, query = rng.normal(size=20), np.r_[1.0, rng.normal(size=3)]
    weights = 2.0 ** (-np.arange(19, -1, -1) / 16.0)
    prior = np.array([0.1, 16.0, 16.0, 16.0])
    covariance = np.linalg.inv(np.diag(prior) + design.T @ (weights[:, None] * design))
    coefficient = covariance @ (design.T @ (weights * target))
    alpha = 2.0 + weights.sum() / 2.0
    beta = 1.0 + (np.dot(weights, (target - design @ coefficient) ** 2) + np.dot(prior, coefficient ** 2)) / 2.0
    expected = np.array([query @ coefficient, np.sqrt(beta / alpha * (1 + query @ covariance @ query)), 2 * alpha])
    conjugate_error = float(np.max(np.abs(expected - nig_predict(design, query, target, weights, prior))))
    assert conjugate_error < 1e-12
    mean, scale, df = pred[..., 0], pred[..., 1], pred[..., 2]
    residual = (y[N_INITIAL:, None, None, :] - mean) / scale
    independent_nll = (gammaln(df / 2) - gammaln((df + 1) / 2)
                       + 0.5 * np.log(df * np.pi) + np.log(scale)
                       + (df + 1) / 2 * np.log1p(residual ** 2 / df))
    score_error = float(np.max(np.abs(independent_nll - scores["nll"])))
    assert score_error < 1e-11
    # Intercept history forecast cannot depend on current statement inputs.
    shifted = x.copy()
    shifted[55] += 123.0
    a = prefix_forecasts(shifted, y, 55, "expanding")
    b = prefix_forecasts(x, y, 55, "expanding")
    for name in ("zero", "history_mean"):
        assert np.array_equal(a[MODELS.index(name)], b[MODELS.index(name)])
    return {"forecast_replay_max_error": replay_error, "future_perturbation_max_error": max_future_error,
            "independent_conjugate_max_error": conjugate_error, "independent_log_score_max_error": score_error,
            "baseline_current_update_invariance": True, "past_only_input_transforms": True}


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    assert not (RESULTS / "completion.json").exists(), "Preserve completed results; use a new version"
    save_json(RESULTS / "launch.json", {"started_utc": datetime.now(timezone.utc).isoformat(),
                                      "protocol_sha256": digest(HERE / "protocol.json"),
                                      "script_sha256": digest(__file__)})
    rows, x, y, scales = load_data()
    pred = all_forecasts(x, y)
    np.savez_compressed(OUT / "forecasts.npz", predictive_parameters=pred, target_scales=scales,
                        dates=np.array([r["date"] for r in rows[N_INITIAL:]]))
    with np.load(OUT / "forecasts.npz") as saved:
        assert np.array_equal(saved["predictive_parameters"], pred)
        pred = saved["predictive_parameters"].copy()
    scores = score(pred, y[N_INITIAL:])
    years = np.array([int(r["year"]) for r in rows[N_INITIAL:]])
    metrics, comparisons = [], []
    hi = MODELS.index("history_mean")
    for ri, recency in enumerate(RECENCY):
        diffs = scores["nll"][:, ri].mean(axis=-1) - scores["nll"][:, ri, hi].mean(axis=-1)[:, None]
        intervals = {str(length): bootstrap_intervals(diffs, years, length) for length in (4, 8)}
        for mi, model in enumerate(MODELS):
            for period, selection in (("all", np.ones(len(years), bool)), ("2019-2020", years <= 2020), ("2022-2026", years >= 2022)):
                metrics.append({"recency": recency, "model": model, "period": period,
                                "events": int(selection.sum()),
                                **{key: float(values[selection, ri, mi].mean()) for key, values in scores.items()}})
            d = diffs[:, mi]
            loo = (d.sum() - d) / (len(d) - 1)
            comparisons.append({"recency": recency, "model": model, "reference": "history_mean",
                                "nll_difference": float(d.mean()),
                                "block4_ci95": intervals["4"][mi], "block8_ci95": intervals["8"][mi],
                                "early_difference": float(d[years <= 2020].mean()),
                                "later_difference": float(d[years >= 2022].mean()),
                                "leave_one_out_mean_range": [float(loo.min()), float(loo.max())]})
    detail = []
    for ri, recency in enumerate(RECENCY):
        for mi, model in enumerate(MODELS):
            for j, name in enumerate(TARGETS):
                for year in ["all", *sorted(set(years.tolist()))]:
                    sel = np.ones(len(years), bool) if year == "all" else years == year
                    detail.append({"recency": recency, "model": model, "target": name, "year": year,
                                   "events": int(sel.sum()), **{k: float(v[sel, ri, mi, j].mean()) for k, v in scores.items()}})
    save_json(RESULTS / "metrics.json", metrics)
    save_json(RESULTS / "comparisons.json", comparisons)
    save_json(RESULTS / "by_target_year.json", detail)
    verification = checks(x, y, pred, scores)
    assert digest(ROOT / PROTOCOL["source"]) == PROTOCOL["source_sha256"]
    assert all(rows[n-1]["target_window_end_utc"] < rows[n]["update_end_utc"] for n in range(1, len(rows)))
    verification.update({"source_unchanged": True, "all_targets_matured_before_next_fit": True,
                         "excluded_2021_in_experiment_arrays": True, "no_ETF_arrays_opened": True,
                         "no_combined_event_cells_extracted": True,
                         "events": 52, "targets": 5, "model_recency_variants": 14,
                         "scored_marginal_forecasts": int(scores["nll"].size),
                         "normalization_initial_prefix": 32})
    save_json(RESULTS / "verification.json", verification)
    support = [{k: r[k] for k in ("meeting_id", "date", "year", "statement_source_row", "press_source_row", "update_end_utc", "target_window_start_utc", "target_window_end_utc", "ed_regime")}
               | {"role": "initial_fit" if i < N_INITIAL else "prequential_evaluation", "prior_eligible_meetings": i}
               for i, r in enumerate(rows)]
    with (RESULTS / "support.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(support[0]))
        writer.writeheader()
        writer.writerows(support)
    table = ["# Statement-to-conference probe", "", "All results are retrospective and exploratory. Lower marginal NLL is better.", "",
             "| Recency | Model | NLL | Std. MSE | 80% coverage | NLL vs history |", "|---|---|---:|---:|---:|---:|"]
    for row in metrics:
        if row["period"] != "all":
            continue
        c = next(c for c in comparisons if c["recency"] == row["recency"] and c["model"] == row["model"])
        table.append(f"| {row['recency']} | {row['model']} | {row['nll']:.6f} | {row['mse']:.6f} | {row['coverage80']:.1%} | {c['nll_difference']:+.6f} |")
    table.extend(["", "52 meeting clusters, five correlated target coordinates; 2019-2020 and 2022-2026. All 2021 observations excluded.",
                  "Input observations are statement-window market changes, not pure causal shocks or news text.",
                  "Frozen protocol, all periods/targets, block intervals and verification accompany this report.", ""])
    (RESULTS / "report.md").write_text("\n".join(table))
    completion = {"finished_utc": datetime.now(timezone.utc).isoformat(), "runtime_seconds": time.perf_counter() - started,
                  "source_sha256": PROTOCOL["source_sha256"], "protocol_sha256": digest(HERE / "protocol.json"),
                  "script_sha256": digest(__file__), "forecast_sha256": digest(OUT / "forecasts.npz"),
                  "artifact_path": str(OUT.relative_to(ROOT)), "status": "complete"}
    save_json(RESULTS / "completion.json", completion)
    print((RESULTS / "report.md").read_text())
    print(json.dumps(verification, indent=2))
    print(json.dumps(completion, indent=2))


if __name__ == "__main__":
    main()
