"""Finish the matched observable readout controls against immutable parent fits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from .artifacts import write_json
from .calibration import apply_display_calibration, fit_display_calibration
from .campaign import evaluate_forecaster, load_inputs
from .evaluation import fit_metric_reference, paired_bootstrap
from .experiment import FitConfig, case_contract, fit, reload_model
from .forecasts import neural_forecast
from .repairs import KINDS, READOUT_SEED, RepairSystem, verify_parent_computation
from .training import source_hash


def run(args):
    project, output, parent_run = (
        args.project.resolve(),
        args.output.resolve(),
        args.parent_run.resolve(),
    )
    if args.mode == "financial" and args.eval_stride != 1:
        raise ValueError("Financial repair comparisons require all eligible date panels")
    cases, outcomes, data_contract, gate = load_inputs(
        project, output, mode=args.mode, manifest=args.manifest
    )
    origins, support = outcomes.origins(cases.formation, "2018-12-31", fit_only=True)
    common = case_contract(cases, outcomes, origins, "2018-12-31")
    reference = fit_metric_reference(cases, outcomes, origins, through="2018-12-31")
    source = parent_run / "source_snapshot/code/modeling/worldline_models/response_v2"
    results, all_frames = [], {}
    write_json(
        output / "repair_plan.json",
        {
            "code_hash": source_hash(),
            "parent_run": str(parent_run),
            "parents": args.parents,
            "kinds": KINDS,
            "steps_per_control": 500,
            "fresh_readout_seed": READOUT_SEED,
            "extra_supervision": "same observable and 0.50 paired conditional labels; "
            "zero embedding auxiliary",
            "raw_summary": "216 lawful latest/5/20/63/126 mean-and-mask coordinates; "
            "64-wide learned bypass",
            "full_reencode": "same full 126-session observations and 500 updates; "
            "parameter/time differences reported",
            "evidence": cases.features.panel.evidence,
            "input_support": support,
            "data_gate": gate,
        },
        immutable=True,
    )
    stage = "pilot" if args.mode == "fixture" else "full"
    for parent_arm in args.parents:
        parent_paths = sorted((parent_run / stage / parent_arm).glob("seed_*/last.pt"))
        if not parent_paths:
            raise ValueError("No immutable parent fits for " + parent_arm)
        for path in parent_paths:
            parent = torch.load(path, map_location="cpu", weights_only=False)
            parent_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            original_result = json.loads(path.with_name("fit_result.json").read_text())
            if parent_hash != original_result["checkpoint_sha256"]:
                raise ValueError("Parent checkpoint changed after its result")
            checked = verify_parent_computation(
                source, parent, cases=cases, case_contract=common, data_contract=data_contract
            )
            correlations = parent["contract"]["correlations"]
            seed = parent["contract"]["config"]["seed"]
            cache = {}
            for kind in KINDS:
                label = parent_arm + "_" + kind.upper()
                print(
                    json.dumps(
                        {
                            "stage": "matched_readout_control",
                            "arm": label,
                            "seed": seed,
                            "updates": 500,
                        }
                    ),
                    flush=True,
                )
                directory = output / label / f"seed_{seed}"
                extra = {
                    "factory": "RepairSystem_v1",
                    "parent_arm": parent_arm,
                    "parent_checkpoint_sha256": parent_hash,
                    "parent_fit_hash": parent["contract_hash"],
                    "kind": kind,
                    "fresh_readout_seed": READOUT_SEED,
                    "verified_parent_compute": checked,
                    "auxiliary_weight": 0.0,
                }
                base = parent_arm if parent_arm in ("D0", "A4") else "A0"

                def factory(k=kind, p=parent, c=cache):
                    return RepairSystem(cases.transforms, p, k, cache=c)

                fitted = fit(
                    cases,
                    outcomes,
                    origins,
                    correlations,
                    FitConfig(base, seed=seed),
                    directory,
                    data_contract=data_contract,
                    project=project,
                    model_factory=factory,
                    extra_contract=extra,
                )
                model, saved = reload_model(directory / "last.pt", cases, model_factory=factory)

                def predict(
                    t, lead, m=model, co=correlations, h=saved["contract_hash"], name=label
                ):
                    forecast = neural_forecast(m, cases, t, co, model_hash=h, lead=lead)
                    forecast.model_id = name
                    return forecast

                frame, summaries = evaluate_forecaster(
                    cases,
                    outcomes,
                    reference,
                    predict,
                    directory / "evaluation",
                    stride=args.eval_stride,
                    seed=seed,
                )
                calibration = fit_display_calibration(frame, start="2020-01-01", end="2020-12-31")
                write_json(directory / "display_calibration.json", calibration, immutable=True)
                calibrated = apply_display_calibration(
                    frame.loc[frame.stage == "stress"], calibration
                )
                display = []
                for h, g in calibrated.loc[calibrated.supported & (calibrated.lead == 0)].groupby(
                    "horizon"
                ):
                    fields = [c for c in ("display_coverage_80", "display_sign_brier") if c in g]
                    values = g.groupby("origin")[fields].mean().mean().to_dict() if fields else {}
                    display.append(
                        {"horizon": int(h), **{name: float(v) for name, v in values.items()}}
                    )
                write_json(directory / "display_stress_summary.json", display, immutable=True)
                result = {
                    "parent_arm": parent_arm,
                    "control": kind,
                    "seed": seed,
                    "fit": fitted,
                    "scores": summaries,
                    "cached_frozen_input_panels": len(cache),
                    "extra_parameters_registered": 216 * 64 + 64,
                }
                results.append(result)
                all_frames.setdefault(label, []).append(frame)
            # Deterministically recomputable input caches are reusable artifacts,
            # separate from learned optimizer/EMA state and matured targets.
            cache_path = output / "frozen_states" / f"{parent_arm}_{seed}.pt"
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            if not cache_path.exists():
                torch.save(
                    {
                        "parent_checkpoint_sha256": parent_hash,
                        "data_contract": data_contract,
                        "transforms_hash": cases.transforms.content_hash,
                        "states": cache,
                    },
                    cache_path,
                )
            write_json(
                cache_path.with_suffix(".json"),
                {
                    "sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
                    "panels": len(cache),
                    "parent_checkpoint_sha256": parent_hash,
                    "scope": "frozen lawful input states, no future labels",
                },
                immutable=True,
            )
    comparisons = {}
    for kind in KINDS:
        direct_key = "D0_" + kind.upper()
        if direct_key not in all_frames:
            continue
        direct = pd.concat(all_frames[direct_key], ignore_index=True)
        direct = direct.loc[direct.stage == "stress"]
        for arm in args.parents:
            key = arm + "_" + kind.upper()
            if arm == "D0" or key not in all_frames:
                continue
            data = pd.concat(all_frames[key], ignore_index=True)
            data = data.loc[data.stage == "stress"]
            comparisons[key] = {
                str(block): paired_bootstrap(data, direct, block=block) for block in (20, 60, 120)
            }
    write_json(output / "paired_repaired_stress.json", comparisons, immutable=True)
    result = {
        "status": "constructed_repair_controls_complete"
        if args.mode == "fixture"
        else "retrospective_repair_controls_complete",
        "evidence": cases.features.panel.evidence,
        "financial_fits": 0 if args.mode == "fixture" else len(results),
        "controls": results,
        "verdict": "No financial or embedding-specific claim from these constructed controls",
        "A4_prototype_note": "The earlier fixture used an expanding intercept prior. "
        "Current A4 uses pooled OOF ridge frozen at fit; "
        "old A4 parents are not eligible for cross-version repair.",
    }
    write_json(output / "repair_result.json", result, immutable=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("fixture", "financial"), required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--eval-stride", type=int, default=1)
    parser.add_argument("--parents", nargs="+", default=["D0", "A0", "A3"])
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({k: v for k, v in result.items() if k != "controls"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
