"""Train/evaluate the fixed direct sensitivities on the same qualified case ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .artifacts import write_json
from .campaign import evaluate_forecaster, load_inputs
from .evaluation import fit_metric_reference
from .experiment import FitConfig, fit, reload_model
from .forecasts import neural_forecast
from .system import fit_correlations
from .temporal_controls import KINDS, DirectControl
from .training import source_hash


def run(args):
    project, output = args.project.resolve(), args.output.resolve()
    if args.mode == "financial" and args.eval_stride != 1:
        raise ValueError("Financial comparisons require all eligible date panels")
    cases, outcomes, contract, gate = load_inputs(
        project, output, mode=args.mode, manifest=args.manifest
    )
    origins, support = outcomes.origins(cases.formation, "2018-12-31", fit_only=True)
    correlations = fit_correlations(cases)
    reference = fit_metric_reference(cases, outcomes, origins, through="2018-12-31")
    steps = 500 if args.mode == "fixture" else 2000
    seeds = [61111] if args.mode == "fixture" else list(range(61111, 61116))
    write_json(
        output / "control_plan.json",
        {
            "code_hash": source_hash(),
            "controls": KINDS,
            "steps": steps,
            "seeds": seeds,
            "evidence": cases.features.panel.evidence,
            "data_gate": gate,
            "support": support,
            "GRU": "two 64-wide recurrent layers in each tower; "
            "same 126 x 12 values/masks/ages, heads and loss",
            "random_state": "same random initialization, freeze shared encoders/value map/fusion, "
            "fit common heads",
            "plain_sensitivity": "same direct model with paired conditional CRPS coefficient zero",
        },
        immutable=True,
    )
    results = []
    for kind in KINDS:
        for seed in seeds:
            print(
                json.dumps({"stage": "direct_control", "arm": kind, "seed": seed, "steps": steps}),
                flush=True,
            )

            def factory(name=kind):
                return DirectControl(cases.transforms, name)

            config = FitConfig(
                "D0", seed=seed, steps=steps, conditional_weight=0 if kind == "D0_PLAIN" else 0.5
            )
            directory = output / kind / f"seed_{seed}"
            result = fit(
                cases,
                outcomes,
                origins,
                correlations,
                config,
                directory,
                data_contract=contract,
                project=project,
                model_factory=factory,
                extra_contract={"factory": "DirectControl_v1", "kind": kind},
            )
            model, saved = reload_model(directory / "last.pt", cases, model_factory=factory)

            def predict(t, lead, m=model, h=saved["contract_hash"], name=kind):
                prediction = neural_forecast(m, cases, t, correlations, model_hash=h, lead=lead)
                prediction.model_id = name
                return prediction

            _, scores = evaluate_forecaster(
                cases,
                outcomes,
                reference,
                predict,
                directory / "evaluation",
                stride=args.eval_stride,
                seed=seed,
            )
            results.append({"arm": kind, "seed": seed, "fit": result, "scores": scores})
    result = {
        "status": "constructed_direct_controls_complete"
        if args.mode == "fixture"
        else "retrospective_direct_controls_complete",
        "evidence": cases.features.panel.evidence,
        "financial_fits": 0 if args.mode == "fixture" else len(results),
        "controls": results,
    }
    write_json(output / "control_result.json", result, immutable=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("fixture", "financial"), required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--eval-stride", type=int, default=1)
    result = run(parser.parse_args())
    print(json.dumps({k: v for k, v in result.items() if k != "controls"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
