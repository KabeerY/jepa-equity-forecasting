from __future__ import annotations

import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .baselines import DistributionRidge, FeatureBank, NormalForecast, ewma_scale, fit_correlations
from .data import file_hash, load_data, object_hash, write_json
from .metrics import normal_crps, paired_block_interval, pinball, query_bank, query_distribution


def _code_hash() -> str:
    return object_hash({p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))})


def _metrics(data, ids, forecast, scale, correlation, names, weights, risk, thresholds):
    levels = np.asarray(data.config["baseline"]["quantiles"])
    target = data.targets[ids]
    quantiles = forecast.quantiles(levels)
    losses = pinball(target / scale, quantiles / scale[None, :, None], levels)
    means, sigmas = query_distribution(forecast.mean, forecast.sigma, correlation, weights)
    query_target = target @ weights.T
    # Each basket/spread has a fixed train-only target scale; never fit to diagnostic outcomes.
    query_scale = (data.targets[data.split_ids("fit")] @ weights.T).std(axis=0)
    query_scores = normal_crps(query_target, means, sigmas) / np.maximum(query_scale, 1e-8)
    origin = data.rows.iloc[ids].reset_index(drop=True)
    scores = origin[["session", "origin_index", "split", "target_end"]].copy()
    scores["pinball"] = losses.mean(axis=(1, 2))
    scores["normalized_mse"] = np.square((target - forecast.mean) / scale).mean(axis=1)
    scores["coverage_10_90"] = (
        (target >= quantiles[:, :, 0]) & (target <= quantiles[:, :, -1])
    ).mean(axis=1)
    scores["basket_crps"] = query_scores[:, :19].mean(axis=1)
    scores["spread_crps"] = query_scores[:, 19:].mean(axis=1)
    scores["year"] = scores.session.dt.year
    scores["stress"] = np.asarray(["ordinary", "elevated", "high"])[
        np.searchsorted(thresholds, risk[ids], side="right")
    ]
    n_assets = target.shape[1]
    forecasts = origin.loc[origin.index.repeat(n_assets)].reset_index(drop=True)
    forecasts["asset"] = np.tile(data.config["target_assets"], len(ids))
    forecasts["target_return"] = target.ravel()
    forecasts["mean"] = forecast.mean.ravel()
    forecasts["sigma"] = forecast.sigma.ravel()
    forecasts["normalized_pinball"] = losses.mean(axis=2).ravel()
    for j, q in enumerate(levels):
        forecasts[f"q{q:.1f}"] = quantiles[:, :, j].ravel()
    queries = pd.DataFrame(query_scores, columns=names)
    queries.insert(0, "session", origin.session)
    queries.insert(1, "split", origin.split)
    numeric = ["pinball", "normalized_mse", "coverage_10_90", "basket_crps", "spread_crps"]
    grouped = pd.concat(
        [
            scores.groupby(["split", "year"], as_index=False)[numeric].mean().assign(view="year"),
            scores.groupby(["split", "stress"], as_index=False)[numeric]
            .mean()
            .assign(view="stress"),
        ],
        ignore_index=True,
    )
    return scores, forecasts, queries, grouped


def _check_complete(folder: Path) -> bool:
    path = folder / "complete.json"
    if not path.exists():
        return False
    recorded = json.loads(path.read_text())
    for filename, digest in recorded["files"].items():
        if not (folder / filename).exists() or file_hash(folder / filename) != digest:
            raise ValueError(f"Completed model artifact changed: {folder / filename}")
    return True


def run_baselines(
    dataset: Path,
    output: Path,
    *,
    allow_exploratory: bool = False,
    resume: bool = False,
    threads: int = 4,
) -> dict:
    if threads < 1:
        raise ValueError("threads must be positive")
    # Bound local memory/BLAS contention; training remains entirely on CPU.
    with threadpool_limits(limits=threads):
        return _run(dataset.resolve(), output.resolve(), allow_exploratory, resume, threads)


def _run(dataset: Path, output: Path, allow_exploratory: bool, resume: bool, threads: int) -> dict:
    data = load_data(dataset)
    cfg = data.config["baseline"]
    fit, selection = data.split_ids("fit"), data.split_ids("selection")
    if len(selection) < 10:
        raise ValueError("Need at least ten selection origins")
    eval_ids = selection
    if allow_exploratory:
        eval_ids = np.concatenate([selection, data.split_ids("diagnostic")])
    if "calibration" in set(data.rows.iloc[eval_ids].split):
        raise AssertionError("Calibration outcomes cannot be evaluated by this runner")
    identity = {
        "dataset_manifest_sha256": file_hash(dataset / "manifest.json"),
        "protocol_sha256": object_hash(data.config),
        "code_sha256": _code_hash(),
        "allow_exploratory": allow_exploratory,
    }
    manifest_path = output / "run_manifest.json"
    if output.exists() and any(output.iterdir()):
        if not resume or not manifest_path.exists():
            raise FileExistsError("Use --resume for a matching run; never overwrite prior evidence")
        previous = json.loads(manifest_path.read_text())
        if previous["identity"] != identity:
            raise ValueError(
                "Resume rejected: dataset, protocol, code, or evaluation scope changed"
            )
    else:
        output.mkdir(parents=True, exist_ok=True)
        previous = {
            "identity": identity,
            "dataset": str(dataset),
            "started_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                p: version(p)
                for p in [
                    "numpy",
                    "pandas",
                    "scipy",
                    "scikit-learn",
                    "pyarrow",
                    "exchange-calendars",
                    "joblib",
                ]
            },
            "cpu_threads": threads,
            "status": "running",
            "calibration_scored": False,
            "neural_training_performed": False,
        }
        write_json(manifest_path, previous)
        write_json(output / "protocol.json", data.config)
    levels = np.asarray(cfg["quantiles"])
    target_scale = np.maximum(data.targets[fit].std(axis=0), 1e-8)
    ewma = ewma_scale(data)
    correlation, factor_correlation = fit_correlations(
        data.targets[fit], ewma[fit], cfg["factor_rank"]
    )
    # Ex-ante broad-equity risk only. These buckets are not retrospectively assigned narratives.
    risk = ewma[:, 0]
    thresholds = np.quantile(risk[fit], [0.5, 0.9])
    names, weights = query_bank(len(data.config["target_assets"]), cfg["seed"])
    write_json(
        output / "fitted_reference.json",
        {
            "target_scale": target_scale.tolist(),
            "stress_thresholds": thresholds.tolist(),
            "stress_measure": (
                "SPY EWMA forecast scale at initial cutoff; fit p50 and p90 thresholds"
            ),
            "correlation": correlation.tolist(),
            "factor_correlation": factor_correlation.tolist(),
            "query_names": names,
            "query_weights": weights.tolist(),
            "query_assets": data.config["target_assets"],
            "selection_refit": False,
        },
    )
    bank = FeatureBank(data)
    all_scores = []
    for name in cfg["models"]:
        folder = output / name
        if _check_complete(folder):
            print(f"Resume: verified {name}", flush=True)
            all_scores.append(pd.read_parquet(folder / "scores.parquet").assign(model=name))
            continue
        started = time.monotonic()
        folder.mkdir(exist_ok=True)
        print(f"Fitting {name} on {len(fit)} origins; selecting on {len(selection)}", flush=True)
        chosen = None
        if name in {"ewma", "factor_ewma"}:
            forecast = NormalForecast(np.zeros_like(data.targets[eval_ids]), ewma[eval_ids])
            selected = {
                "model": name,
                "penalty": None,
                "candidates": [],
                "mean_head": "zero",
                "variance_head": "pre-cutoff EWMA",
            }
        else:
            x = bank.design(name)
            candidates, best_score = [], float("inf")
            for penalty in cfg["ridge_penalty_per_sample"]:
                model = DistributionRidge().fit(
                    x[fit], data.targets[fit], data.future_variance[fit], target_scale, penalty
                )
                predicted = model.predict(x[selection]).quantiles(levels)
                score = float(
                    pinball(
                        data.targets[selection] / target_scale,
                        predicted / target_scale[None, :, None],
                        levels,
                    ).mean()
                )
                if not np.isfinite(score):
                    raise FloatingPointError(f"Nonfinite selection score: {name}, {penalty}")
                candidates.append({"penalty_per_sample": penalty, "selection_pinball": score})
                if score < best_score:
                    best_score, chosen = score, model
            selected = {
                "model": name,
                "penalty": chosen.model.alpha / len(fit),
                "features": x.shape[1],
                "candidates": candidates,
                "mean_head": "ridge",
                "variance_head": "log future realized variance",
            }
            # Freeze choice before diagnostic scoring; do not refit on selection/calibration.
            write_json(folder / "selection.json", selected)
            joblib.dump(
                {
                    "model": chosen,
                    "transforms": bank.state(),
                    "identity": identity,
                    "model_name": name,
                },
                folder / "baseline.joblib",
            )
            forecast = chosen.predict(x[eval_ids])
        write_json(folder / "selection.json", selected)
        corr = factor_correlation if name == "factor_ewma" else correlation
        scores, forecasts, queries, grouped = _metrics(
            data, eval_ids, forecast, target_scale, corr, names, weights, risk, thresholds
        )
        for filename, frame in [
            ("scores", scores),
            ("forecasts", forecasts),
            ("query_scores", queries),
            ("regime_scores", grouped),
        ]:
            frame.to_parquet(folder / f"{filename}.parquet", index=False)
        write_json(
            folder / "complete.json",
            {
                "seconds": time.monotonic() - started,
                "files": {
                    p.name: file_hash(p) for p in folder.iterdir() if p.name != "complete.json"
                },
            },
        )
        all_scores.append(scores.assign(model=name))
        print(f"Completed {name} in {time.monotonic() - started:.1f}s", flush=True)
    scores = pd.concat(all_scores, ignore_index=True)
    score_columns = ["pinball", "normalized_mse", "coverage_10_90", "basket_crps", "spread_crps"]
    means = scores.groupby(["model", "split"], as_index=False)[score_columns].mean()
    means.to_csv(output / "summary.csv", index=False)
    comparisons = []
    for family in ("summary", "pca", "raw"):
        pairs = [
            (f"{family}_updated", f"{family}_initial"),
            (f"{family}_interaction", f"{family}_updated"),
        ]
        for candidate, reference in pairs:
            if candidate not in cfg["models"] or reference not in cfg["models"]:
                continue
            for split in ("selection", "diagnostic"):
                a = scores.loc[(scores.model == candidate) & (scores.split == split)]
                b = scores.loc[(scores.model == reference) & (scores.split == split)]
                if a.empty:
                    continue
                paired = a.merge(b, on="origin_index", suffixes=("_a", "_b"), validate="one_to_one")
                if len(paired) != len(a) or len(paired) != len(b):
                    raise AssertionError("Model comparison support mismatch")
                difference = (paired.pinball_a - paired.pinball_b).to_numpy()
                for block in cfg["bootstrap_blocks_sessions"]:
                    interval = paired_block_interval(
                        difference,
                        paired.origin_index.to_numpy(),
                        block,
                        cfg["bootstrap_repetitions"],
                        cfg["seed"],
                    )
                    comparisons.append(
                        {
                            "candidate": candidate,
                            "reference": reference,
                            "split": split,
                            "relative_improvement": float(
                                -difference.mean() / paired.pinball_b.mean()
                            ),
                            **interval,
                        }
                    )
    write_json(output / "comparisons.json", {"comparisons": comparisons})
    previous.update(
        {
            "status": "complete",
            "completed_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "models_completed": cfg["models"],
            "fit_origins": len(fit),
            "selection_origins": len(selection),
            "diagnostic_origins": int(
                len(data.split_ids("diagnostic")) if allow_exploratory else 0
            ),
            "reserved_calibration_origins": len(data.split_ids("calibration")),
        }
    )
    write_json(manifest_path, previous)
    lines = [
        "# Forecast-revision baseline run",
        "",
        "Retrospective exploratory results. No neural model was trained. "
        "All models fit only through 2018; hyperparameters use 2019–2020. "
        "2021 calibration is reserved and unscored. Diagnostics are not untouched confirmation.",
        "",
        "| Model | Period | Normalized pinball ↓ | Mean MSE ↓ | 10–90% coverage |",
        "|---|---|---:|---:|---:|",
    ]
    for row in means.itertuples():
        lines.append(
            f"| {row.model} | {row.split} | {row.pinball:.6f} | "
            f"{row.normalized_mse:.6f} | {row.coverage_10_90:.3f} |"
        )
    lines.extend(
        [
            "",
            "The Gaussian variance head forecasts realized risk; it is an approximate "
            "predictive law, not a calibrated market simulator. EWMA and factor-EWMA share "
            "identical marginals and differ only in their dependence assumption.",
            "",
            "Per-year and pre-cutoff stress breakdowns: each model's regime_scores.parquet. "
            "Year labels can describe known episodes but are not model inputs. "
            "Stress buckets use fit-only SPY volatility thresholds and do not identify "
            "all economic mechanisms. Frozen-versus-retrained evaluation remains later work.",
            "",
            "Paired session-block intervals are in comparisons.json. "
            "They are exploratory, without multiplicity correction. "
            "The predeclared practical improvement threshold is "
            f"{100 * cfg['practical_improvement_fraction']:.1f}%.",
            "",
            "## Data limitations",
            "",
        ]
    )
    lines.extend(f"- {limitation}" for limitation in data.config.get("limitations", []))
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return {"output": str(output), "manifest": previous, "scores": means.to_dict(orient="records")}
