"""Bounded, matched early-period shared-market comparison and historical delivery."""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import write_bytes, write_json
from .calibration import apply_display_calibration, fit_display_calibration
from .classical import classical_forecast, fit_classical
from .evaluation import aggregate, fit_metric_reference, score_panel
from .experiment import FitConfig, fit, initialize, reload_model
from .features import FeaturePanel, PricePanel
from .forecasts import make_receipts, neural_forecast
from .market_data import CONFIG, MarketCaseBook, prepare
from .schema import digest
from .stock_data import file_hash
from .system import fit_correlations
from .training import source_hash
from .transforms import FittedTransforms

KEYS = ["stage", "origin", "lead", "horizon", "security_id"]
JOINT_KEYS = ["stage", "origin", "lead", "horizon", "query_id"]


def read(path):
    return json.loads(path.read_text())


def frame_write(path, frame):
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(path), frame, check_dtype=False)
    else:
        buffer = io.BytesIO()
        frame.to_parquet(buffer, index=False)
        write_bytes(path, buffer.getvalue())
    return {"file": str(path), "sha256": file_hash(path), "rows": len(frame)}


def export_inputs(cases, directory, contract):
    f, p = cases.features, cases.features.panel
    arrays = {
        "prices": p.prices,
        "splits": p.splits,
        "bar_available_at": p.available_at,
        "values": f.values,
        "available_at": f.available_at,
        "age": f.age,
        "context": f.context,
        "context_available_at": f.context_available_at,
        "context_age": f.context_age,
        "raw_returns": f.raw_returns,
        "raw_factors": f.raw_factors,
        "segment": f.segment,
        "issue_times": f.issue_times,
        "asset_indices": f.asset_indices,
        "fit_assets": cases.fit_assets,
        "active": cases.active,
    }
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    path = directory / "history_inputs.npz"
    write_bytes(path, buffer.getvalue())
    write_json(
        directory / "history_inputs_manifest.json",
        {
            "sha256": file_hash(path),
            "data_contract": contract,
            "sessions": list(p.sessions),
            "security_ids": list(p.security_ids),
            "issuer_ids": list(p.issuer_ids),
            "formation": cases.formation,
            "source_lag": cases.source_lag,
            "array_names": list(arrays),
            "targets_or_future_packets": False,
            "serving_policy": "Replay slices this observed-history archive at the requested issue "
            "before constructing cases",
        },
        immutable=True,
    )


def load_history_inputs(directory, asof=None):
    """No OutcomeBook, target packet, training label, or optimizer is loaded."""
    metadata = read(directory / "history_inputs_manifest.json")
    if file_hash(directory / "history_inputs.npz") != metadata["sha256"]:
        raise ValueError("Historical input archive changed")
    sessions = tuple(metadata["sessions"])
    end = len(sessions) if asof is None else sessions.index(asof) + 1
    with np.load(directory / "history_inputs.npz", allow_pickle=False) as archive:
        static = {k: archive[k].copy() for k in ("asset_indices", "fit_assets")}
        a = {k: archive[k][:end].copy() for k in archive.files if k not in static}
    panel = PricePanel(
        sessions[:end],
        tuple(metadata["security_ids"]),
        tuple(metadata["issuer_ids"]),
        a["prices"],
        a["splits"],
        a["bar_available_at"],
        "retrospective",
    )
    features = FeaturePanel(
        panel,
        static["asset_indices"],
        *[
            a[k]
            for k in (
                "values",
                "available_at",
                "age",
                "context",
                "context_available_at",
                "context_age",
                "raw_returns",
                "raw_factors",
                "segment",
                "issue_times",
            )
        ],
        source_lag=metadata["source_lag"],
        active=a["active"],
    )
    return MarketCaseBook(
        features,
        FittedTransforms.from_dict(read(directory / "inputs/fit_transforms.json")),
        static["fit_assets"],
        formation=metadata["formation"],
        active=a["active"],
        source_lag=metadata["source_lag"],
    )


def evaluate(cases, outcomes, reference, predict, directory, protocol, seed):
    write_json(
        directory / "evaluation_contract.json",
        {
            "code_hash": source_hash(),
            "reference_hash": reference["reference_hash"],
            "protocol_hash": digest(protocol),
            "seed": seed,
            "scenario_seed": 61112061,
            "draws": protocol["evaluation_draws"],
            "calendar_stride": 1,
        },
        immutable=True,
    )
    frames, joints = [], []
    for stage in ("select", "calibrate", "score"):
        individual_path, joint_path = (
            directory / f"{stage}_scores.parquet",
            directory / f"{stage}_joint.parquet",
        )
        if individual_path.exists() and joint_path.exists():
            scores, joint = pd.read_parquet(individual_path), pd.read_parquet(joint_path)
        else:
            start, end = protocol[stage]
            rows, queries = [], []
            for t, day in enumerate(cases.features.panel.sessions):
                if not start <= day <= end or t < 1:
                    continue
                if cases.features.panel.sessions[t - 1] <= protocol["fit_through"]:
                    continue
                for lead in (0, 1):
                    forecast = predict(t, lead)
                    individual, query = score_panel(
                        cases, outcomes, forecast, reference, through=end
                    )
                    rows.extend(individual)
                    queries.extend(query)
            scores, joint = pd.DataFrame(rows), pd.DataFrame(queries)
            for frame in (scores, joint):
                frame["seed"], frame["stage"] = seed, stage
            frame_write(individual_path, scores)
            frame_write(joint_path, joint)
        write_json(directory / f"{stage}_summary.json", aggregate(scores), immutable=True)
        frames.append(scores)
        joints.append(joint)
    return pd.concat(frames, ignore_index=True), pd.concat(joints, ignore_index=True)


def inputs(project, output, lag):
    directory = output / f"lag{lag}"
    cases, outcomes, contract, protocol = prepare(project, directory, lag)
    origins, support = outcomes.origins(
        protocol["formation"], protocol["fit_through"], fit_only=True
    )
    if (directory / "inputs/correlations.json").exists():
        correlation = read(directory / "inputs/correlations.json")
        reference = read(directory / "inputs/metric_reference.json")
    else:
        correlation = fit_correlations(cases, through=protocol["fit_through"])
        reference = fit_metric_reference(cases, outcomes, origins, through=protocol["fit_through"])
        write_json(directory / "inputs/correlations.json", correlation, immutable=True)
        write_json(directory / "inputs/metric_reference.json", reference, immutable=True)
        write_json(directory / "fit_support.json", support, immutable=True)
    return cases, outcomes, contract, protocol, origins, correlation, reference


def baseline_task(project, output):
    initialize(61111)
    for lag in (1, 0):
        cases, outcomes, contract, protocol, origins, correlation, reference = inputs(
            project, output, lag
        )
        directory = output / f"lag{lag}"
        export_inputs(cases, directory, contract)
        path = directory / "classical/model.json"
        if path.exists():
            model = read(path)
        else:
            model = fit_classical(
                cases, outcomes, origins, correlation, through=protocol["fit_through"]
            )
            write_json(path, model, immutable=True)
        for arm in protocol["baselines"]:
            print(json.dumps({"phase": "baseline", "lag": lag, "arm": arm}), flush=True)
            evaluate(
                cases,
                outcomes,
                reference,
                lambda t, lead, a=arm, m=model, c=cases: classical_forecast(m, a, c, t, lead=lead),
                directory / "classical" / arm,
                protocol,
                61111,
            )
    write_json(
        output / "baseline_complete.json",
        {"status": "complete", "code_hash": source_hash()},
        immutable=True,
    )


def arm_task(project, output, arm):
    for lag in (1, 0):
        cases, outcomes, contract, protocol, origins, correlation, reference = inputs(
            project, output, lag
        )
        seeds = protocol["seeds"] if lag == 1 else protocol["sensitivity_seeds"]
        for seed in seeds:
            directory = output / f"lag{lag}" / arm / f"seed_{seed}"
            print(json.dumps({"phase": "fit", "lag": lag, "arm": arm, "seed": seed}), flush=True)
            result = fit(
                cases,
                outcomes,
                origins,
                correlation,
                FitConfig(
                    arm,
                    seed=seed,
                    steps=protocol["steps"],
                    batch_dates=protocol["batch_dates"],
                    through=protocol["fit_through"],
                    checkpoint_every=100,
                ),
                directory,
                data_contract=contract,
                project=project,
            )
            model, saved = reload_model(directory / "last.pt", cases)
            print(
                json.dumps(
                    {
                        "phase": "evaluate",
                        "lag": lag,
                        "arm": arm,
                        "seed": seed,
                        "fit_seconds": result["elapsed_optimization_seconds"],
                    }
                ),
                flush=True,
            )
            evaluate(
                cases,
                outcomes,
                reference,
                lambda t,
                lead,
                m=model,
                c=cases,
                corr=correlation,
                h=saved["contract_hash"]: neural_forecast(m, c, t, corr, model_hash=h, lead=lead),
                directory / "evaluation",
                protocol,
                seed,
            )
            write_json(output / f"worker_{arm}.json", {"lag": lag, "seed": seed, "completed": True})
    write_json(
        output / f"worker_{arm}_complete.json",
        {"status": "complete", "code_hash": source_hash()},
        immutable=True,
    )


def load_frames(output, lag, protocol):
    individuals, joints = {}, {}
    for arm in (*protocol["baselines"], *protocol["arms"]):
        seeds = [61111] if arm in protocol["baselines"] or lag == 0 else protocol["seeds"]
        paths = (
            [output / f"lag{lag}" / "classical" / arm]
            if arm in protocol["baselines"]
            else [output / f"lag{lag}" / arm / f"seed_{s}" / "evaluation" for s in seeds]
        )
        individuals[arm] = pd.concat(
            [
                pd.read_parquet(p / f"{stage}_scores.parquet")
                for p in paths
                for stage in ("select", "calibrate", "score")
            ],
            ignore_index=True,
        )
        joints[arm] = pd.concat(
            [
                pd.read_parquet(p / f"{stage}_joint.parquet")
                for p in paths
                for stage in ("select", "calibrate", "score")
            ],
            ignore_index=True,
        )
    return individuals, joints


def match_support(frames, keys):
    ledger = pd.concat(
        [frame[keys + ["supported"]] for frame in frames.values()], ignore_index=True
    )
    common = ledger.groupby(keys).supported.all().rename("common_supported")
    result, losses = {}, {}
    for arm, frame in frames.items():
        merged = frame.merge(common, on=keys, validate="many_to_one")
        losses[arm] = int((merged.supported & ~merged.common_supported).sum())
        merged["raw_supported"] = merged.supported
        merged["supported"] = merged.common_supported
        result[arm] = merged.drop(columns="common_supported")
    return result, losses


def joint_summary(frame):
    result = []
    data = frame.loc[frame.supported].copy()
    data["query_kind"] = np.where(data.query_id.str.startswith("spread"), "spread", "basket")
    for (lead, horizon, split, kind), group in data.groupby(
        ["lead", "horizon", "query_split", "query_kind"]
    ):
        metrics = [
            k for k in ("normalized_crps", "crps", "co_loss_brier", "variogram_score") if k in group
        ]
        per_case = group.groupby(["origin", "query_id"])[metrics].mean()
        values = per_case.groupby("origin").mean().mean()
        result.append(
            {
                "lead": int(lead),
                "horizon": int(horizon),
                "query_split": split,
                "kind": kind,
                "dates": group.origin.nunique(),
                "query_outcomes_per_seed": len(per_case),
                **{k: float(v) for k, v in values.items() if np.isfinite(v)},
            }
        )
    return result


def paired_calendar(left, right, sessions, block, horizon=None, joint=False):
    keys = ["origin", "horizon", "query_id" if joint else "security_id"]

    def values(frame):
        use = frame.supported & frame.stage.eq("score") & frame.lead.eq(0)
        use &= frame.query_split.eq("validation") if joint else frame.issuer_fold.eq("fit")
        if horizon is not None:
            use &= frame.horizon.eq(horizon)
        return frame.loc[use].groupby(keys).normalized_crps.mean()

    pairs = pd.concat([values(left).rename("a"), values(right).rename("b")], axis=1).dropna()
    if pairs.empty:
        return {"status": "no_common_outcomes"}
    pairs["delta"] = pairs.a - pairs.b
    by_date = pairs.groupby(["origin", "horizon"]).delta.mean().groupby("origin").mean()
    days = [
        d
        for d in sessions
        if left.loc[left.stage.eq("score")].origin.min() <= d <= left.origin.max()
    ]
    x = by_date.reindex(days).to_numpy()
    rng = np.random.default_rng([61112621, block, horizon or 0, int(joint)])
    draws = []
    for _ in range(20):
        starts = rng.integers(0, len(x), (500, int(np.ceil(len(x) / block))))
        indexes = ((starts[..., None] + np.arange(block)) % len(x)).reshape(500, -1)[:, : len(x)]
        draws.extend(np.nanmean(x[indexes], axis=1).tolist())
    return {
        "status": "exploratory_paired_calendar_block_interval",
        "block": block,
        "horizon": horizon,
        "dates": len(by_date),
        "calendar_dates": len(x),
        "difference_first_minus_second": float(np.nanmean(x)),
        "interval_95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "resamples": 10000,
        "seeds_averaged_before_resampling": True,
        "query_set": "validation_joint" if joint else "fit_issuer_marginals",
    }


def summarize(project, output):
    initialize(61111)
    protocol = read(project / CONFIG)
    scorecard, comparisons, selected = {}, {}, {}
    for lag in (1, 0):
        frames, joints = load_frames(output, lag, protocol)
        frames, marginal_loss = match_support(frames, KEYS)
        joints, joint_loss = match_support(joints, JOINT_KEYS)
        table = {}
        for arm, frame in frames.items():
            table[arm] = {}
            frame_write(output / f"lag{lag}/comparison/{arm}_matched_scores.parquet", frame)
            frame_write(output / f"lag{lag}/comparison/{arm}_matched_joint.parquet", joints[arm])
            for stage in ("select", "calibrate", "score"):
                table[arm][stage] = aggregate(frame.loc[frame.stage.eq(stage)])
                table[arm][stage]["joint"] = joint_summary(
                    joints[arm].loc[joints[arm].stage.eq(stage)]
                )
        candidates = [a for a in frames if a != "FACTOR_INDEPENDENT"]
        chosen = min(candidates, key=lambda a: table[a]["select"]["primary_F"])
        selected[str(lag)] = {
            "selected": chosen,
            "delivery_seed": 61111,
            "selection_scores": {a: table[a]["select"]["primary_F"] for a in candidates},
        }
        scorecard[str(lag)] = {
            "arms": table,
            "marginal_common_support_loss": marginal_loss,
            "joint_common_support_loss": joint_loss,
        }
        sessions = read(output / f"lag{lag}/history_inputs_manifest.json")["sessions"]
        pairs = [
            ("D0", "DISCOUNTED_FACTOR"),
            ("A0", "D0"),
            ("A0", "DISCOUNTED_FACTOR"),
            ("A1", "A0"),
            ("A3", "A0"),
            ("A3", "A1"),
            ("A3", "D0"),
            ("FACTOR", "FACTOR_INDEPENDENT"),
        ]
        pairs += [(chosen, b) for b in ("RIDGE", "DISCOUNTED_FACTOR", "D0") if b != chosen]
        comparisons[str(lag)] = {
            a + "_minus_" + b: [
                paired_calendar(frames[a], frames[b], sessions, block, h)
                for block in (60, 20, 120)
                for h in (None, 1, 5, 20)
            ]
            + [
                paired_calendar(joints[a], joints[b], sessions, block, joint=True)
                for block in (60, 20, 120)
            ]
            for a, b in dict.fromkeys(pairs)
        }
        seed_frame = frames[chosen].loc[frames[chosen].seed.eq(61111)]
        calibration = fit_display_calibration(
            seed_frame, start=protocol["calibrate"][0], end=protocol["calibrate"][1]
        )
        write_json(output / f"lag{lag}/display_calibration.json", calibration, immutable=True)
        overlay = apply_display_calibration(
            seed_frame.loc[seed_frame.stage.eq("score")], calibration
        )
        frame_write(output / f"lag{lag}/display_score.parquet", overlay)
    write_json(
        output / "selection.json",
        {"primary_source_lag": 1, "by_lag": selected, "selected": selected["1"]["selected"]},
        immutable=True,
    )
    write_json(output / "scorecard.json", scorecard, immutable=True)
    write_json(output / "paired_comparisons.json", comparisons, immutable=True)
    # Save one real, named historical forecast from the validation-selected model.
    cases = load_history_inputs(output / "lag1", "2017-01-03")
    t = cases.features.panel.sessions.index("2017-01-03")
    chosen = selected["1"]["selected"]
    if chosen in protocol["arms"]:
        directory = output / "lag1" / chosen / "seed_61111"
        model, saved = reload_model(directory / "last.pt", cases)
        forecast = neural_forecast(
            model,
            cases,
            t,
            read(output / "lag1/inputs/correlations.json"),
            model_hash=saved["contract_hash"],
        )
    else:
        forecast = classical_forecast(read(output / "lag1/classical/model.json"), chosen, cases, t)
    receipts = make_receipts(
        cases, forecast, output / "selected_replay", security_id=cases.asset_ids[0]
    )
    result = {
        "status": "completed_bounded_shared_market_comparison",
        "full_financial_fits": 24,
        "optimizer_updates": 48000,
        "selected": chosen,
        "code_hash": source_hash(),
        "primary_lag": 1,
        "zero_lag_sensitivity_seeds": 1,
        "receipt_count": len(receipts),
        "later_period_gate_passed": False,
        "stock_history_only_jepa_branch": "closed",
    }
    write_json(output / "result.json", result, immutable=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--task", choices=["baselines", "D0", "A0", "A1", "A3", "summarize"], required=True
    )
    args = parser.parse_args()
    begin = time.perf_counter()
    if args.task == "baselines":
        baseline_task(args.project, args.output)
    elif args.task == "summarize":
        print(json.dumps(summarize(args.project, args.output)), flush=True)
    else:
        arm_task(args.project, args.output, args.task)
    print(
        json.dumps(
            {"task": args.task, "status": "complete", "seconds": time.perf_counter() - begin}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
