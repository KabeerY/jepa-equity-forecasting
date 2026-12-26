"""Audit saved forecasts and summarize the frozen local study without fitting any model.

This lives outside the scientific-code hash so reporting cannot invalidate training resume.
All comparisons are retrospective diagnostics; this script does not select a new model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from worldline_models.revision.data import file_hash, load_data, object_hash, write_json
from worldline_models.revision.metrics import paired_block_interval
from worldline_models.temporal.training import code_hash

METRICS = ["pinball", "normalized_mse", "coverage_10_90", "basket_crps", "spread_crps"]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def table(frame: pd.DataFrame) -> str:
    def cell(value):
        return f"{value:.6f}" if isinstance(value, (float, np.floating)) else str(value)

    rows = [
        list(frame.columns),
        ["---"] * len(frame.columns),
        *frame.to_numpy().tolist(),
    ]
    return "\n".join("| " + " | ".join(map(cell, row)) + " |" for row in rows)


def audit_forecasts(data, score_path: Path, forecast_path: Path) -> pd.DataFrame:
    """Recompute marginal metrics independently from the exported quantile table."""
    ids = np.concatenate([data.split_ids("selection"), data.split_ids("diagnostic")])
    expected = data.rows.iloc[ids].set_index("origin_index").sort_index()
    score = pd.read_parquet(score_path).set_index("origin_index").sort_index()
    if not score.index.is_unique or not score.index.equals(expected.index):
        raise ValueError(f"Origin support mismatch: {score_path}")
    for name in ("session", "split", "target_end"):
        pd.testing.assert_series_equal(score[name], expected[name], check_names=False)
    if set(score.split) != {"selection", "diagnostic"}:
        raise ValueError("Calibration or fit outcomes found in forecast exports")
    if not np.isfinite(score[METRICS].to_numpy()).all():
        raise ValueError(f"Nonfinite scores: {score_path}")

    assets = data.config["target_assets"]
    forecast = pd.read_parquet(forecast_path).set_index(["origin_index", "asset"])
    index = pd.MultiIndex.from_product([expected.index, assets])
    if not forecast.index.is_unique or set(forecast.index) != set(index):
        raise ValueError(f"Asset/origin support mismatch: {forecast_path}")
    forecast = forecast.reindex(index)
    shape = (len(expected), len(assets))
    target = forecast.target_return.to_numpy().reshape(shape)
    ids_by_origin = pd.Series(np.arange(len(data.origins)), index=data.origins)
    np.testing.assert_array_equal(
        target, data.targets[ids_by_origin.loc[expected.index]]
    )
    for name in ("session", "split", "target_end"):
        np.testing.assert_array_equal(
            forecast[name], np.repeat(expected[name], len(assets))
        )
    levels = np.asarray(data.config["baseline"]["quantiles"])
    quantiles = forecast[[f"q{q:.1f}" for q in levels]].to_numpy().reshape(*shape, -1)
    mean = forecast["mean"].to_numpy().reshape(shape)
    sigma = forecast.sigma.to_numpy().reshape(shape)
    if (
        not np.isfinite(quantiles).all()
        or not np.isfinite(sigma).all()
        or (sigma <= 0).any()
    ):
        raise ValueError(f"Invalid distribution parameters: {forecast_path}")
    if (np.diff(quantiles, axis=2) < 0).any():
        raise ValueError(f"Crossing quantiles: {forecast_path}")
    np.testing.assert_allclose(
        quantiles, mean[..., None] + sigma[..., None] * norm.ppf(levels)
    )
    scale = np.maximum(data.targets[data.split_ids("fit")].std(axis=0), 1e-8)
    error = (target[..., None] - quantiles) / scale[None, :, None]
    loss = np.where(error >= 0, levels * error, (levels - 1) * error)
    coverage = ((target >= quantiles[..., 0]) & (target <= quantiles[..., -1])).mean(
        axis=1
    )
    np.testing.assert_allclose(
        score.pinball, loss.mean(axis=(1, 2)), rtol=1e-6, atol=1e-9
    )
    np.testing.assert_allclose(
        forecast.normalized_pinball, loss.mean(axis=2).ravel(), rtol=1e-6
    )
    np.testing.assert_allclose(
        score.normalized_mse, (((target - mean) / scale) ** 2).mean(axis=1)
    )
    np.testing.assert_array_equal(score.coverage_10_90, coverage)
    return score.reset_index()


def review(root: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Use a fresh report directory: {output}")
    cfg = read_json(root / "config/modeling/temporal_revision_v1.json")
    dataset = root / cfg["dataset"]
    suite_dir = root / "artifacts/research/temporal_revision_v1/local_suite"
    suite = read_json(suite_dir / "suite.json")
    if suite["status"] != "complete":
        raise ValueError("Wait for the full frozen suite to complete")
    if suite["identity"]["code_sha256"] != code_hash():
        raise ValueError("Scientific code has changed since training")
    if suite["identity"]["config_sha256"] != object_hash(cfg):
        raise ValueError("Suite configuration has changed")
    data = load_data(dataset)
    source = read_json(dataset / "manifest.json")
    if file_hash(Path(source["source"])) != source["source_sha256"]:
        raise ValueError("Original source snapshot changed")

    frames, runs, hashes = [], [], {}

    def record(path: Path):
        hashes[str(path.relative_to(root))] = file_hash(path)

    def add(label, seed, score_path, forecast_path, query_path):
        scores = audit_forecasts(data, score_path, forecast_path)
        queries = pd.read_parquet(query_path)
        query_names = [c for c in queries if c not in {"session", "split"}]
        if len(query_names) != 47 or len(queries) != len(scores):
            raise ValueError(f"Joint query support mismatch: {query_path}")
        if not np.isfinite(queries[query_names].to_numpy()).all():
            raise ValueError(f"Nonfinite joint query scores: {query_path}")
        np.testing.assert_array_equal(queries.session, scores.session)
        np.testing.assert_array_equal(queries.split, scores.split)
        np.testing.assert_allclose(
            queries[query_names[:19]].mean(axis=1), scores.basket_crps
        )
        np.testing.assert_allclose(
            queries[query_names[19:]].mean(axis=1), scores.spread_crps
        )
        frames.append(scores.assign(model=label, seed=seed))
        for path in (score_path, forecast_path, query_path):
            record(path)

    for path in sorted(suite_dir.glob("*/manifest.json")):
        run, metadata = path.parent, read_json(path)
        if (
            metadata["status"] != "complete"
            or metadata["completed_epochs"] != cfg["epochs"]
        ):
            raise ValueError(f"Incomplete full-budget run: {run}")
        if metadata["identity"]["code_sha256"] != code_hash():
            raise ValueError(f"Scientific code differs: {run}")
        if metadata["identity"]["data_manifest_sha256"] != file_hash(
            dataset / "manifest.json"
        ):
            raise ValueError(f"Dataset differs: {run}")
        if file_hash(run / "best.pt") != metadata["best_sha256"]:
            raise ValueError(f"Checkpoint digest mismatch: {run}")
        seed = metadata["identity"]["seed"]
        label = run.name.removesuffix(f"_{seed}")
        evaluation = run / "evaluation_exploratory"
        evidence = read_json(evaluation / "summary.json")
        if evidence["checkpoint_sha256"] != metadata["best_sha256"]:
            raise ValueError(f"Evaluation used another checkpoint: {run}")
        record(path)
        record(run / "best.pt")
        record(run / "last.pt")
        record(evaluation / "summary.json")
        runs.append(
            {
                "run": run.name,
                "family": label,
                "seed": seed,
                "parameters": metadata["parameter_count"],
                "best_epoch": metadata["best_epoch"],
                "seconds": metadata["elapsed_seconds"],
                "selection": metadata["best_selection"],
                "date_centered_effective_rank": evidence[
                    "date_centered_effective_rank"
                ],
            }
        )
        modes = {s["mode"] for s in evidence["scores"]}
        for mode in sorted(modes):
            add(
                f"{label}/{mode}",
                seed,
                evaluation / f"{mode}_scores.parquet",
                evaluation / f"{mode}_forecasts.parquet",
                evaluation / f"{mode}_queries.parquet",
            )
        if label.startswith("core_"):
            for control in ("head_repair", "history_rescue"):
                folder = run / control
                meta = read_json(folder / "summary.json")
                if meta["identity"]["parent_sha256"] != metadata["best_sha256"]:
                    raise ValueError(f"Control parent mismatch: {folder}")
                if file_hash(folder / "best.pt") != meta["best_sha256"]:
                    raise ValueError(f"Control checkpoint changed: {folder}")
                record(folder / "summary.json")
                record(folder / "best.pt")
                add(
                    f"{label}/{control}",
                    seed,
                    folder / "scores.parquet",
                    folder / "forecasts.parquet",
                    folder / "queries.parquet",
                )

    baseline = root / cfg["baseline_results"]
    for path in sorted(baseline.glob("*/complete.json")):
        for filename, digest in read_json(path)["files"].items():
            if file_hash(path.parent / filename) != digest:
                raise ValueError(f"Baseline artifact changed: {path.parent / filename}")
        add(
            path.parent.name,
            -1,
            path.parent / "scores.parquet",
            path.parent / "forecasts.parquet",
            path.parent / "query_scores.parquet",
        )

    all_scores = pd.concat(frames, ignore_index=True)
    # Average losses, not distributions. This is not an ensemble accuracy estimate.
    per_date = all_scores.groupby(["model", "split", "origin_index"], as_index=False)[
        METRICS
    ].mean()
    per_seed = all_scores.groupby(["model", "split", "seed"], as_index=False)[
        METRICS
    ].mean()
    summary = per_date.groupby(["model", "split"], as_index=False)[METRICS].mean()
    bounds = (
        per_seed.groupby(["model", "split"])
        .agg(
            seeds=("seed", "nunique"),
            seed_pinball_min=("pinball", "min"),
            seed_pinball_max=("pinball", "max"),
        )
        .reset_index()
    )
    summary = summary.merge(bounds, on=["model", "split"])
    yearly = all_scores.groupby(["model", "split", "year"], as_index=False)[
        METRICS
    ].mean()
    stress = all_scores.groupby(["model", "split", "stress"], as_index=False)[
        METRICS
    ].mean()

    pairs = [
        ("core_D/revised", "core_B/revised"),
        ("core_B/revised", "core_B/initial"),
        ("core_D/head_repair", "core_B/head_repair"),
        ("core_C/head_repair", "core_A/head_repair"),
        ("core_B/head_repair", "core_A/head_repair"),
        ("core_B/head_repair", "core_B/revised"),
        ("core_B/revised", "reencode_B/revised"),
        ("core_B/revised", "ewma"),
        ("core_B/revised", "pca_updated"),
        *[(f"core_{arm}/history_rescue", f"core_{arm}/head_repair") for arm in "ABCD"],
    ]
    comparisons = []
    for candidate, reference in pairs:
        for split in ("selection", "diagnostic"):
            a = per_date[
                (per_date.model == candidate) & (per_date.split == split)
            ].set_index("origin_index")
            b = per_date[
                (per_date.model == reference) & (per_date.split == split)
            ].set_index("origin_index")
            if a.empty or not a.index.equals(b.index):
                raise ValueError(f"Mismatched paired support: {candidate}, {reference}")
            for metric in ("pinball", "basket_crps", "spread_crps"):
                for block in cfg["bootstrap_blocks_sessions"]:
                    interval = paired_block_interval(
                        (a[metric] - b[metric]).to_numpy(),
                        a.index.to_numpy(),
                        block,
                        cfg["bootstrap_repetitions"],
                        cfg["seeds"][0],
                    )
                    comparisons.append(
                        {
                            "candidate": candidate,
                            "reference": reference,
                            "split": split,
                            "metric": metric,
                            "relative_improvement": 1
                            - a[metric].mean() / b[metric].mean(),
                            **interval,
                        }
                    )

    if len(runs) != suite["neural_runs"]:
        raise ValueError("Parent run count differs from suite manifest")
    selected = read_json(suite_dir / "selection_decisions.json")
    main = [
        "ewma",
        "pca_updated",
        "core_A/initial",
        "core_B/initial",
        "core_B/revised",
        "core_C/initial",
        "core_D/revised",
        "reencode_B/revised",
    ]
    main_table = summary[summary.model.isin(main)][
        [
            "model",
            "split",
            "seeds",
            "pinball",
            "coverage_10_90",
            "basket_crps",
            "spread_crps",
        ]
    ]
    control_table = summary[summary.model.str.contains("head_repair|history_rescue")][
        [
            "model",
            "split",
            "pinball",
            "coverage_10_90",
        ]
    ]
    paired = pd.DataFrame(comparisons)
    comparison_table = paired[
        (paired.metric == "pinball") & (paired.block_sessions == 60)
    ][
        [
            "candidate",
            "reference",
            "split",
            "relative_improvement",
            "mean_difference",
            "low_95",
            "high_95",
        ]
    ].copy()
    comparison_table["improvement_percent"] = 100 * comparison_table.pop(
        "relative_improvement"
    )
    visible_years = yearly[
        yearly.model.isin(["ewma", "pca_updated", "core_B/revised", "core_D/revised"])
    ][
        [
            "model",
            "split",
            "year",
            "pinball",
            "coverage_10_90",
        ]
    ]
    run_frame = pd.DataFrame(runs)
    text = f"""# Temporal revision v1: completed local comparison

All results are retrospective and exploratory. Lower scores are better. Coverage refers to
the nominal 80% interval. Multi-seed entries average each seed's losses; they are not forecasts
from an ensemble. The same 499 selection and 1,161 diagnostic origins support every comparison.
Calibration 2021 remains unscored. Training used 1,998 origins and all 30 declared epochs per run.

## Completion and selection

- Completed {suite["neural_runs"]} parent runs and {suite["head_control_runs"]} frozen-head controls.
- Core selection incumbent: **{selected["incumbent_arm"]}**. B is direct initial/revised supervision;
  D adds forward JEPA. Promotion required at least 1% improvement on 2019–2020 selection data.
- All core models have the same 37,986-parameter configuration. Operator/relation variants can
  differ in parameter count; they share data, output law and epoch budget, not identical FLOPs.
- Summed parent training time: {run_frame.seconds.sum():.1f} seconds across saved runs. This excludes
  head controls, evaluation, paused wall time, and reporting. Epoch zero was selected in
  {(run_frame.best_epoch == 0).sum()} parent runs.
- Conditional Gaussian means/scales use a fixed fit-period shrinkage correlation. This is not
  a learned dynamic copula or a joint-path model. The 64-session control also changes the risk
  history and normalizer; it is a complete history restriction rather than a token-count ablation.

{table(pd.DataFrame(selected["component_screens"]))}

## Core and simple baselines

{table(main_table)}

## Frozen-state controls

All four parent arms receive a fresh 20-epoch revised head. History rescue supplies causal
history summaries to that same-capacity head; state-only repair supplies zeros in that branch.
These are bounded optimization controls. Failure of this rescue view does not prove state
sufficiency. Re-encoding uses the same allowed context update without target-ETF t+1 prices.

{table(control_table)}

## Paired primary-score diagnostics

Positive improvement percent favors the candidate. Negative difference favors the candidate.
Intervals resample paired date losses, averaged over seeds, in 60-session blocks. The machine
readable file also includes 20/120-session sensitivity and basket/spread scores. Intervals are
nominal, exploratory and unadjusted for multiple comparisons; seeds are not independent markets.
Selection intervals describe reused development data and are not confirmation evidence.

{table(comparison_table)}

## Year-level risk diagnostics

Years are reporting groups, not narrative inputs or identified causes. Stress groups use only
pre-cutoff SPY EWMA volatility and fit-period thresholds; all groups are in stress_scores.csv.
This study trains through 2018 and does not refit. Results cannot establish behavior under a
different online retraining recipe. Yearly coverage is descriptive and has temporal dependence.

{table(visible_years)}

## Reproducibility and limits

The auditor rechecked source/checkpoint hashes, matching date/asset support, future targets,
finite positive scales, non-crossing quantiles, and independently recomputed exported marginal
pinball, MSE and coverage. Basket/spread aggregates were checked against saved per-query scores;
the dependence model itself was not independently re-estimated by this audit.

Prices are retrospectively adjusted, historical 18:00 availability is assumed, and the eight
surviving ETFs are a fixed case study. No historical S&P 500, causal, identity-migration, profit,
calibrated-tail, or validated world-model claim follows. These forecasts are not registered in
the dashboard. There is no TimesFM, Chronos, Mamba, CUDA or full-panel training result here.

Report generation does not alter model selection, train a model, access calibration outcomes,
or license redistribution of the private derived-data bundle. A later confirmation protocol,
calibration/inference integration and executable trading study remain separate work.
"""
    output.mkdir(parents=True)
    summary.to_csv(output / "summary.csv", index=False)
    per_seed.to_csv(output / "seed_scores.csv", index=False)
    run_frame.to_csv(output / "run_inventory.csv", index=False)
    yearly.to_csv(output / "year_scores.csv", index=False)
    stress.to_csv(output / "stress_scores.csv", index=False)
    per_date.to_parquet(output / "paired_date_scores.parquet", index=False)
    write_json(output / "comparisons.json", {"comparisons": comparisons})
    (output / "report.md").write_text(text)
    for path in (
        suite_dir / "suite.json",
        suite_dir / "selection_decisions.json",
        dataset / "manifest.json",
        root / "config/modeling/temporal_revision_v1.json",
    ):
        record(path)
    result = {
        "status": "passed",
        "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "scientific_code_sha256": code_hash(),
        "reporter_sha256": file_hash(Path(__file__)),
        "neural_runs": len(runs),
        "head_controls": suite["head_control_runs"],
        "forecast_tables_audited": len(frames),
        "baseline_variants": 11,
        "selection_origins": 499,
        "diagnostic_origins": 1161,
        "assets": 8,
        "calibration_scored": False,
        "files": hashes,
        "report_files": {p.name: file_hash(p) for p in output.iterdir() if p.is_file()},
    }
    write_json(output / "verification.json", result)
    return {k: v for k, v in result.items() if k not in {"files", "report_files"}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            review(Path(args.project_root).resolve(), Path(args.output).resolve()),
            indent=2,
        )
    )
