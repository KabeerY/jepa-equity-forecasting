"""Replay frozen forecast readouts and two daily-intercept controls on common support."""

import argparse
import hashlib
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score_paths(paths, truth, names, weights, scales, pooled, crps):
    # The published forecasters compound float64 representations of their daily returns.
    terminal = np.cumprod(1.0 + paths[:, names, :].astype(np.float64), axis=-1) - 1.0
    sample = terminal[:, :, [0, 4, 19]].transpose(1, 2, 0)
    lower, median, upper = np.quantile(sample, [0.1, 0.5, 0.9], axis=-1)
    portfolio = np.einsum("qn,nhs->qhs", weights, sample)
    return {
        "marginal_crps": (crps(sample, truth) / scales[names]).mean(axis=0),
        "joint_crps": (crps(portfolio, weights @ truth) / pooled).mean(axis=0),
        "coverage80": ((lower <= truth) & (truth <= upper)).mean(axis=0),
        "median_mae": np.abs(median - truth).mean(axis=0),
        "mean_abs_median": np.abs(median).mean(axis=0),
    }


def candidate_paths(model, state, fixed, factors, residuals):
    original = model.paths(state, factors, residuals, lead=0)[0]
    yield "none", original
    for count in range(1, len(fixed) + 1):
        for fields in itertools.combinations(fixed, count):
            mixed = replace(state, **{field: fixed[field] for field in fields})
            yield "+".join(fields), model.paths(mixed, factors, residuals, lead=0)[0]

    zero_intercept = replace(state, intercept=torch.zeros_like(state.intercept))
    zero_paths = model.paths(zero_intercept, factors, residuals, lead=0)[0]
    yield "zero_intercept", zero_paths
    first_day_only = zero_paths.clone()
    first_day_only[..., 0] = original[..., 0]
    yield "one_day_intercept_then_zero", first_day_only


def main(run):
    directory = run / "lag1"
    snapshot = read(run / "source_snapshot_manifest.json")
    assert sha(run / "source_snapshot.tar.gz") == snapshot["archive_sha256"]
    for entry in snapshot["files"]:
        assert sha(run / "source_snapshot" / entry["file"]) == entry["sha256"]
    sys.path.insert(0, str((run / "source_snapshot/code/modeling").resolve()))
    from worldline_models.response_v2.experiment import reload_model
    from worldline_models.response_v2.market_run import load_history_inputs
    from worldline_models.response_v2.metrics import ensemble_crps
    from worldline_models.response_v2.objectives import query_weights
    from worldline_models.response_v2.schema import digest

    cases = load_history_inputs(directory)
    protocol = read(directory / "protocol.json")
    seeds = protocol["seeds"]
    fit_names = np.flatnonzero(cases.fit_assets)
    fit_ids = tuple(cases.asset_ids[i] for i in fit_names)
    scales = cases.transforms.scales_for(cases.asset_ids)
    pooled = np.asarray(cases.transforms.pooled_target_scales)
    controls = read(directory / "classical/model.json")
    assert controls["model_hash"] == digest(
        {k: v for k, v in controls.items() if k != "model_hash"}
    )
    coefficients = torch.tensor(controls["factor_coefficients"], dtype=torch.float32)
    fixed = {
        "intercept": coefficients[:, 0].unsqueeze(0),
        "slopes": coefficients[:, 1:].unsqueeze(0),
        "scale": torch.tensor(
            controls["factor_residual_scale"], dtype=torch.float32
        ).unsqueeze(0),
    }
    corr = np.asarray(controls["correlations"]["residual"])
    assert np.array_equal(
        corr, read(directory / "inputs/correlations.json")["residual"]
    )
    models = {}
    for seed in seeds:
        fit = directory / "A3" / f"seed_{seed}"
        assert (
            sha(fit / "last.pt") == read(fit / "fit_result.json")["checkpoint_sha256"]
        )
        model, saved = reload_model(fit / "last.pt", cases)
        assert (
            saved["contract"]["data"]
            == read(directory / "history_inputs_manifest.json")["data_contract"]
        )
        models[seed] = model

    # Use the exact scoring support, separately from the history-only forecast function.
    comp = directory / "comparison"
    filters = [("stage", "==", "score"), ("lead", "==", 0), ("supported", "==", True)]
    rows = pd.read_parquet(
        comp / "FACTOR_matched_scores.parquet",
        filters=filters + [("issuer_fold", "==", "fit")],
        columns=["origin", "security_id", "horizon", "target_return"],
    )
    joint_rows = pd.read_parquet(
        comp / "FACTOR_matched_joint.parquet",
        filters=filters + [("query_split", "==", "validation")],
        columns=["origin", "horizon", "query_id"],
    )
    queries = query_weights(fit_ids)["validation"]
    query_ids = np.array([q["id"] for q in queries])
    query_matrix = np.array([q["weights"] for q in queries])
    sessions = {day: i for i, day in enumerate(cases.features.panel.sessions)}
    records = []
    for day, outcomes in rows.groupby("origin"):
        target = outcomes.pivot(
            index="security_id", columns="horizon", values="target_return"
        ).reindex(index=fit_ids, columns=[1, 5, 20])
        present = target.notna().all(axis=1).to_numpy()
        assert np.array_equal(present, target.notna().any(axis=1).to_numpy())
        names = fit_names[present]
        truth = target.to_numpy()[present]
        allowed = (query_matrix[:, ~present] == 0).all(axis=1)
        expected = joint_rows.loc[joint_rows.origin == day]
        assert len(expected) == 3 * allowed.sum()
        assert set(query_ids[allowed]) == set(expected.query_id)
        weights = query_matrix[allowed][:, present]
        history, issues, all_names = cases.batch(
            [sessions[day]], lead=0, training=False
        )
        factors, residuals = cases.scenario_inputs(
            issues, all_names, corr, count=512, seed=61112061
        )
        for seed, model in models.items():
            with torch.inference_mode():
                state = model.encode(history)
                for label, paths in candidate_paths(
                    model, state, fixed, factors, residuals
                ):
                    result = score_paths(
                        paths.numpy(),
                        truth,
                        names,
                        weights,
                        scales,
                        pooled,
                        ensemble_crps,
                    )
                    for j, horizon in enumerate((1, 5, 20)):
                        records.append(
                            {
                                "date": day,
                                "horizon": horizon,
                                "seed": seed,
                                "fixed_fields": label,
                                **{k: v[j] for k, v in result.items()},
                            }
                        )

    results = pd.DataFrame(records)
    means = results.groupby(["fixed_fields", "horizon"]).mean(numeric_only=True)
    summaries = {}
    for label in results.fixed_fields.unique():
        table = means.loc[label].drop(columns="seed")
        seed_scores = (
            results[results.fixed_fields.eq(label)]
            .groupby("seed")[["marginal_crps", "joint_crps"]]
            .mean()
        )
        summaries[label] = {
            "F": table.marginal_crps.mean(),
            "J": table.joint_crps.mean(),
            "per_seed": seed_scores.T.to_dict(),
            "by_horizon": table.T.to_dict(),
        }
    # Check both parent models, and every A3 seed, against the published score files.
    errors = []
    for arm, label in (("FACTOR", "intercept+slopes+scale"), ("A3", "none")):
        for source, metric, extra in (
            ("scores", "marginal_crps", ("issuer_fold", "==", "fit")),
            ("joint", "joint_crps", ("query_split", "==", "validation")),
        ):
            original = pd.read_parquet(
                comp / f"{arm}_matched_{source}.parquet",
                filters=filters + [extra],
                columns=["origin", "seed", "horizon", "normalized_crps"],
            )
            expected = original.groupby(
                ["origin", "seed", "horizon"]
            ).normalized_crps.mean()
            actual = results.loc[results.fixed_fields.eq(label)].set_index(
                ["date", "seed", "horizon"]
            )[metric]
            parent = actual.reindex(expected.index)
            assert len(parent) and not parent.isna().any()
            errors.append(
                float(np.max(np.abs(parent.to_numpy() - expected.to_numpy())))
            )
    largest_error = max(errors)
    assert largest_error < 2e-6, largest_error
    assert np.isclose(
        summaries["one_day_intercept_then_zero"]["by_horizon"][1]["marginal_crps"],
        summaries["none"]["by_horizon"][1]["marginal_crps"],
        atol=1e-13,
        rtol=0,
    )
    return {
        "status": "post_hoc_frozen_readout_diagnostic",
        "dates": rows.origin.nunique(),
        "observations_per_horizon": rows.groupby("horizon").size().to_dict(),
        "seeds": seeds,
        "joint_queries": sorted(joint_rows.query_id.unique()),
        "source_archive_sha256": snapshot["archive_sha256"],
        "max_date_horizon_seed_parent_score_discrepancy": largest_error,
        "readouts": summaries,
        "new_optimizer_updates": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(main(args.run), indent=2, allow_nan=False))
