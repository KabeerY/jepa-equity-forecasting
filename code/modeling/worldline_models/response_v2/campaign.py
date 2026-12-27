"""One explicit fixture or qualified-financial command: validate, fit, score, resume."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import write_json
from .calibration import fit_display_calibration
from .cases import CaseBook, OutcomeBook
from .classical import CLASSICAL, classical_forecast, fit_classical
from .evaluation import aggregate, fit_metric_reference, paired_bootstrap, score_panel
from .experiment import FitConfig, fit, reload_model
from .fixtures import load_fixture, prepare_fixture
from .forecasts import make_receipts, neural_forecast
from .qualification import DataGateError, validate_financial_manifest
from .system import ARMS, fit_correlations
from .training import source_hash
from .transforms import FittedTransforms, fit_transforms
from .windows import SessionClock


def load_inputs(project: Path, output: Path, *, mode: str, manifest: Path | None):
    if mode == "fixture":
        if manifest is None:
            prepare_fixture(output / "inputs")
            manifest = output / "inputs/fixture_manifest.json"
        panel, features, fit_assets, metadata = load_fixture(manifest)
        contract = {
            "evidence": "synthetic_fixture",
            "fixture_manifest_hash": metadata["manifest_hash"],
            "prices_sha256": metadata["prices_sha256"],
        }
        formation = metadata["formation_session"]
        report = {
            "status": "constructed_input_loaded",
            "financial_optimization_enabled": False,
            "fit_issuers": int(fit_assets.sum()),
            "heldout_issuers": int((~fit_assets).sum()),
        }
    else:
        if manifest is None:
            raise DataGateError(
                {
                    "failures": [
                        "No complete historical financial manifest exists; "
                        "formation eligibility is not price/action qualification"
                    ],
                    "financial_optimization_enabled": False,
                }
            )
        panel, features, fit_assets, contract, report = validate_financial_manifest(
            project, manifest
        )
        formation = report["formation_session"]
    write_json(output / "data_gate.json", report)
    transform_path = output / "inputs/fit_transforms.json"
    if transform_path.exists():
        transforms = FittedTransforms.from_dict(json.loads(transform_path.read_text()))
    else:
        transforms = fit_transforms(features, fit_assets, clock=SessionClock(), formation=formation)
        write_json(transform_path, transforms.to_dict(), immutable=True)
    cases = CaseBook(features, transforms, fit_assets, formation=formation)
    return cases, OutcomeBook(cases), contract, report


def _write_frame(path: Path, frame: pd.DataFrame) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        saved = pd.read_parquet(path)
        pd.testing.assert_frame_equal(saved, frame, check_dtype=False)
    else:
        temporary = path.with_suffix(".temporary.parquet")
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)
    return {
        "file": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(frame),
    }


def evaluate_forecaster(
    cases, outcomes, reference, predict, output: Path, *, stride: int, seed: int
) -> tuple[pd.DataFrame, dict]:
    metadata = {
        "code_hash": source_hash(),
        "reference_hash": reference["reference_hash"],
        "stride": stride,
        "seed": seed,
    }
    write_json(output / "evaluation_contract.json", metadata, immutable=True)
    frames, summaries = [], {}
    end_archive = cases.features.panel.sessions[-1]
    for stage, start, end in (
        ("select", "2019-01-01", "2019-12-31"),
        ("calibrate", "2020-01-01", "2020-12-31"),
        ("stress", "2022-01-01", end_archive),
    ):
        all_origins, support = outcomes.origins(start, end, evaluation=True)
        origins = all_origins[::stride]
        scores_path, joint_path = (
            output / f"{stage}_scores.parquet",
            output / f"{stage}_joint.parquet",
        )
        if scores_path.exists() and joint_path.exists():
            scores, joint = pd.read_parquet(scores_path), pd.read_parquet(joint_path)
        else:
            rows, joint_rows = [], []
            for t in origins:
                for lead in (0, 1):
                    forecast = predict(int(t), lead)
                    individual, queries = score_panel(
                        cases, outcomes, forecast, reference, through=end
                    )
                    rows.extend(individual)
                    joint_rows.extend(queries)
            scores, joint = pd.DataFrame(rows), pd.DataFrame(joint_rows)
            scores["seed"] = seed
            scores["stage"] = stage
            _write_frame(scores_path, scores)
            _write_frame(joint_path, joint)
        summary = aggregate(scores)
        summary.update(
            input_support=support,
            evaluated_date_stride=stride,
            scores_sha256=hashlib.sha256(scores_path.read_bytes()).hexdigest(),
            joint_sha256=hashlib.sha256(joint_path.read_bytes()).hexdigest(),
        )
        write_json(output / f"{stage}_summary.json", summary, immutable=True)
        frames.append(scores)
        summaries[stage] = summary
    return pd.concat(frames, ignore_index=True), summaries


def run(args) -> dict:
    project, output = args.project.resolve(), args.output.resolve()
    if args.mode == "financial" and args.eval_stride != 1:
        raise ValueError("Financial comparisons require the full eligible date ledger")
    try:
        cases, outcomes, data_contract, gate = load_inputs(
            project, output, mode=args.mode, manifest=args.manifest
        )
    except DataGateError as error:
        write_json(output / "data_gate.json", error.report)
        return {
            "status": "financial_data_gate_blocked",
            "report": error.report,
            "financial_fits": 0,
        }
    origins, support = outcomes.origins(cases.formation, "2018-12-31", fit_only=True)
    correlations = fit_correlations(cases)
    reference = fit_metric_reference(cases, outcomes, origins, through="2018-12-31")
    write_json(output / "fit_support.json", support, immutable=True)
    write_json(output / "inputs/correlations.json", correlations, immutable=True)
    write_json(output / "inputs/metric_reference.json", reference, immutable=True)
    execution = {
        "mode": args.mode,
        "evidence": cases.features.panel.evidence,
        "code_hash": source_hash(),
        "data_contract": data_contract,
        "transforms_hash": cases.transforms.content_hash,
        "financial_data_gate": gate,
        "eval_stride": args.eval_stride,
        "arms": args.arms,
        "classical_arms": args.classical_arms,
        "pilot_steps": 500,
        "warmup_steps": 200,
        "full_steps": 2000,
        "full_seeds": [61111, 61112, 61113, 61114, 61115],
    }
    write_json(output / "execution_contract.json", execution, immutable=True)
    if args.stage == "validate":
        return {"status": "validated_inputs", "fit_support": support, "financial_fits": 0}
    classical_path = output / "classical/model.json"
    if classical_path.exists():
        classical = json.loads(classical_path.read_text())
    else:
        classical = fit_classical(cases, outcomes, origins, correlations, through="2018-12-31")
        write_json(classical_path, classical, immutable=True)
    all_frames, score_summaries = {}, {}
    for arm in args.classical_arms:
        print(json.dumps({"stage": "classical_evaluation", "arm": arm}), flush=True)
        frame, scores = evaluate_forecaster(
            cases,
            outcomes,
            reference,
            lambda t, lead, a=arm: classical_forecast(classical, a, cases, t, lead=lead),
            output / "classical" / arm,
            stride=args.eval_stride,
            seed=61111,
        )
        all_frames[arm], score_summaries[arm] = frame, scores
    fits = []
    if args.stage != "baselines":
        for arm in args.arms:
            pilot_dir = output / "pilot" / arm / "seed_61111"
            print(json.dumps({"stage": "pilot", "arm": arm, "updates": 500}), flush=True)
            pilot = fit(
                cases,
                outcomes,
                origins,
                correlations,
                FitConfig(arm),
                pilot_dir,
                data_contract=data_contract,
                project=project,
            )
            fits.append(pilot)
            # A fixture exercises every principal path at 500 updates. It does not
            # consume a five-seed financial budget or yield a financial verdict.
            seeds = (
                [61111]
                if args.mode == "fixture" or args.stage == "pilot"
                else list(range(61111, 61116))
            )
            for seed in seeds:
                fitted_dir = pilot_dir
                if args.mode == "financial" and args.stage == "all":
                    fitted_dir = output / "full" / arm / f"seed_{seed}"
                    fitted = fit(
                        cases,
                        outcomes,
                        origins,
                        correlations,
                        FitConfig(arm, seed=seed, steps=2000),
                        fitted_dir,
                        data_contract=data_contract,
                        project=project,
                    )
                    fits.append(fitted)
                model, saved = reload_model(fitted_dir / "last.pt", cases)
                frame, scores = evaluate_forecaster(
                    cases,
                    outcomes,
                    reference,
                    lambda t, lead, m=model, h=saved["contract_hash"]: neural_forecast(
                        m, cases, t, correlations, model_hash=h, lead=lead
                    ),
                    fitted_dir / "evaluation",
                    stride=args.eval_stride,
                    seed=seed,
                )
                if arm in all_frames:
                    all_frames[arm] = pd.concat([all_frames[arm], frame], ignore_index=True)
                else:
                    all_frames[arm] = frame
                score_summaries[f"{arm}/seed_{seed}"] = scores
    # Selection reads 2019 only. Calibration and stress are attached after the choice.
    selection = {}
    for name, frame in all_frames.items():
        selected = frame.loc[
            (frame.stage == "select")
            & frame.supported
            & (frame.lead == 0)
            & (frame.issuer_fold == "fit")
        ]
        if len(selected):
            selection[name] = float(
                selected.groupby(["seed", "horizon", "origin"])
                .normalized_crps.mean()
                .groupby(["seed", "horizon"])
                .mean()
                .groupby("seed")
                .mean()
                .mean()
            )
    if not selection:
        raise ValueError("No eligible development-selection scores")
    winner = min(selection, key=lambda name: (selection[name], name))
    chosen = all_frames[winner]
    calibration = fit_display_calibration(
        chosen.loc[chosen.seed == 61111], start="2020-01-01", end="2020-12-31"
    )
    write_json(
        output / "selection.json",
        {
            "criterion": "2019 revised fit-issuer date-weighted normalized empirical CRPS; "
            "average seeds first",
            "scores": selection,
            "selected_family": winner,
            "delivery_seed": 61111,
            "seed_policy": "prespecified seed; never best-seed selection",
            "scope": execution["evidence"],
        },
        immutable=True,
    )
    write_json(output / "display_calibration.json", calibration, immutable=True)
    comparisons = {}
    for name, frame in all_frames.items():
        if name == winner:
            continue
        # A deterministic classical law is copied as the same reference per neural
        # seed; this does not count the repeated baseline as independent evidence.
        left, right = chosen.loc[chosen.stage == "stress"], frame.loc[frame.stage == "stress"]
        left_seeds, right_seeds = set(left.seed), set(right.seed)
        if left_seeds != right_seeds:
            if len(right_seeds) == 1:
                right = pd.concat(
                    [right.assign(seed=s) for s in sorted(left_seeds)], ignore_index=True
                )
            elif len(left_seeds) == 1:
                left = pd.concat(
                    [left.assign(seed=s) for s in sorted(right_seeds)], ignore_index=True
                )
        comparisons[name] = {
            str(block): paired_bootstrap(left, right, block=block) for block in (20, 60, 120)
        }
    write_json(output / "paired_stress_comparisons.json", comparisons, immutable=True)
    # Named historical replay is after fit, select and diagnostic calibration.
    replay_origins, _ = outcomes.origins(
        "2022-01-01", cases.features.panel.sessions[-1], evaluation=True
    )
    if len(replay_origins):
        t = int(replay_origins[0])
        if winner in CLASSICAL:
            prediction = classical_forecast(classical, winner, cases, t)
        else:
            parent = (
                output
                / ("pilot" if args.mode == "fixture" or args.stage == "pilot" else "full")
                / winner
                / "seed_61111"
            )
            model, saved = reload_model(parent / "last.pt", cases)
            prediction = neural_forecast(
                model, cases, t, correlations, model_hash=saved["contract_hash"]
            )
        n = int(np.flatnonzero(prediction.supported & cases.fit_assets)[0])
        receipts = make_receipts(
            cases, prediction, output / "named_replay", security_id=cases.asset_ids[n]
        )
        repeated = make_receipts(
            cases, prediction, output / "named_replay", security_id=cases.asset_ids[n]
        )
        if receipts != repeated:
            raise ValueError("Immutable named replay differs")
    result = {
        "status": "constructed_campaign_complete"
        if args.mode == "fixture"
        else "retrospective_forecasting_comparison_complete",
        "evidence": execution["evidence"],
        "selected_family": winner,
        "development_F": selection[winner],
        "financial_fits": 0 if args.mode == "fixture" else len(fits),
        "fits": fits,
        "score_summaries": score_summaries,
        "scientific_verdict": "Constructed engineering evidence only"
        if args.mode == "fixture"
        else "Apply material-improvement, point-error, coverage and repair criteria "
        "before a JEPA claim",
        "not_yet_completed": [
            "E2 independent capability interventions",
            "matched frozen-state repairs and raw-history rescue",
            "independent E6 labels",
            "eligible E7 later refit",
            "execution-price-qualified backtest",
        ],
    }
    write_json(output / "campaign_result.json", result, immutable=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("fixture", "financial"), required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--stage", choices=("validate", "baselines", "pilot", "all"), default="all")
    parser.add_argument("--eval-stride", type=int, default=1)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--classical-arms", nargs="+", choices=CLASSICAL, default=list(CLASSICAL))
    args = parser.parse_args()
    if args.eval_stride < 1:
        parser.error("Evaluation stride must be positive")
    result = run(args)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("score_summaries", "fits", "report")},
            indent=2,
        ),
        flush=True,
    )
    if result["status"] == "financial_data_gate_blocked":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
