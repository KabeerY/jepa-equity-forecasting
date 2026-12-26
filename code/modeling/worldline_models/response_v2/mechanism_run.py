"""Run the independent E2 capability comparison with the shared actual optimizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .artifacts import write_json
from .experiment import FitConfig, fit, reload_model
from .mechanisms import (
    POST_ISSUES,
    TRAIN_ISSUES,
    TRAIN_WORLDS,
    WORLDS,
    EpisodeCases,
    EpisodeOutcomes,
    analytic_distances,
    calibrated_detection,
    episode_correlations,
    exact_invariance,
    fit_episode_transforms,
    generate_episodes,
    learned_distances,
)
from .schema import digest
from .training import source_hash
from .transforms import FittedTransforms


def progress(value):
    print(json.dumps(value), flush=True)


def run(
    output: Path,
    *,
    training_episodes: int = 4096,
    evaluation_episodes: int = 512,
    steps: int = 2000,
    arms=("D0", "A1", "A3"),
):
    output.mkdir(parents=True, exist_ok=True)
    full = training_episodes == 4096 and evaluation_episodes == 512 and steps == 2000
    contract = {
        "scope": "constructed E2 capability only; no financial observations or forecast skill",
        "code_hash": source_hash(),
        "training_episodes": training_episodes,
        "evaluation_episodes_per_world": evaluation_episodes,
        "steps": steps,
        "training_worlds": TRAIN_WORLDS,
        "evaluation_worlds": WORLDS,
        "arms": list(arms),
        "train_namespace": 61112141,
        "null_namespace": 61112151,
        "evaluation_namespace": 61112161,
        "series_length": 128,
        "assets": 32,
        "change_step": 64,
        "training_issues": TRAIN_ISSUES,
        "query_issues": POST_ISSUES,
        "query": "fixed 0 and +/- unit factor coordinates; "
        "observed coordinate-box support, rank and 50 observations",
        "null_budget": "5% per issuer-episode maximum over four checks; randomized boundary ties",
        "training_packet": "same causal raw-price features and paired observable/auxiliary loss "
        "as financial runner",
        "simulation_units": "unit-scale r=b'f+0.5*t7; exactly rescaled by 0.01 "
        "to shared decimal-return interface",
        "anchor_fit": "1024 fixed-seed training-factor observations; "
        "all feature/response units use training episodes only",
        "fixed_budget_complete": full,
    }
    write_json(output / "mechanism_contract.json", contract, immutable=True)
    identity = exact_invariance()
    if (
        identity["common_Q_slope_max_distance_under_factor_variance"]
        > identity["numerical_tolerance"]
        or identity["oracle_response_distance_under_rotation"] <= 0
    ):
        raise ValueError("Exact E2 linear positive/negative control failed")
    write_json(output / "exact_invariance.json", identity, immutable=True)
    train = generate_episodes(training_episodes, namespace=contract["train_namespace"])
    path = output / "fit_transforms.json"
    if path.exists():
        transforms = FittedTransforms.from_dict(json.loads(path.read_text()))
    else:
        transforms = fit_episode_transforms(train, progress=progress)
        write_json(path, transforms.to_dict(), immutable=True)
    cases = EpisodeCases(train, transforms)
    outcomes = EpisodeOutcomes(cases)
    correlations = episode_correlations(cases)
    write_json(output / "correlations.json", correlations, immutable=True)
    origins = np.asarray([e * 128 + t for e in range(training_episodes) for t in TRAIN_ISSUES])
    data_contract = {
        "evidence": "synthetic_fixture",
        "generator_data_hash": train.content_hash,
        "scope": "independent constructed episodes; source namespaces are not exchange dates",
    }
    fits, models = {}, {}
    for arm in arms:
        progress({"stage": "E2_capability_fit", "arm": arm, "steps": steps})
        config = FitConfig(
            arm, steps=steps, warmup=min(200, steps - 1), through=transforms.fit_through
        )
        fits[arm] = fit(
            cases,
            outcomes,
            origins,
            correlations,
            config,
            output / "fits" / arm,
            data_contract=data_contract,
        )
        models[arm], _ = reload_model(output / "fits" / arm / "last.pt", cases)
    null = generate_episodes(
        evaluation_episodes, namespace=contract["null_namespace"], world="stable"
    )
    null_stats = analytic_distances(null)
    null_cases = EpisodeCases(null, transforms)
    null_queries = {}
    for arm, model in models.items():
        prediction, slope = learned_distances(model, null_cases, progress=progress)
        null_queries[arm + "_packet"] = prediction
        null_queries[arm + "_slope"] = slope
    results = {}
    for world in WORLDS:
        progress({"stage": "E2_evaluation_world", "world": world})
        data = generate_episodes(
            evaluation_episodes, namespace=contract["evaluation_namespace"], world=world
        )
        statistics = analytic_distances(data)
        supported = statistics["supported"]
        result = {}
        arrays = {"supported": supported}
        for name, distances in statistics["distances"].items():
            result[name] = calibrated_detection(
                null_stats["distances"][name],
                distances,
                supported,
                world=world,
                namespace=contract["evaluation_namespace"],
            )
            arrays[name] = distances
        eval_cases = EpisodeCases(data, transforms)
        for arm, model in models.items():
            prediction, slope = learned_distances(model, eval_cases, progress=progress)
            for name, distances in ((arm + "_packet", prediction), (arm + "_slope", slope)):
                result[name] = calibrated_detection(
                    null_queries[name],
                    distances,
                    supported,
                    world=world,
                    namespace=contract["evaluation_namespace"],
                )
                arrays[name] = distances
        archive = output / (world + "_distances.npz")
        if not archive.exists():
            np.savez_compressed(archive, **arrays)
        else:
            with np.load(archive) as saved:
                for name, value in arrays.items():
                    np.testing.assert_array_equal(saved[name], value)
        write_json(output / (world + "_detection.json"), result, immutable=True)
        results[world] = result
    write_json(
        output / "null_calibration_data.json",
        {
            "namespace": contract["null_namespace"],
            "data_hash": null.content_hash,
            "separate_from_training_and_evaluation": True,
        },
        immutable=True,
    )
    # Keep pass/fail mathematical controls separate from the empirical capability.
    oracle = results["beta_rotation"]["oracle"]
    random = results["beta_rotation"]["randomized_state"]
    result = {
        "status": "E2_constructed_capability_complete" if full else "E2_reduced_engineering_check",
        "scope": contract["scope"],
        "contract_hash": digest(contract),
        "fits": fits,
        "exact_control": identity,
        "oracle_strong_beta_detection": oracle["planted_beta_detection_rate"],
        "randomized_state_strong_beta_detection": random["planted_beta_detection_rate"],
        "oracle_positive_control_passed": oracle["planted_beta_detection_rate"] is not None
        and oracle["planted_beta_detection_rate"] > 0.95,
        "weak_support_abstentions": results["weak_support"]["oracle"][
            "unsupported_issuer_episodes"
        ],
        "all_worlds": results,
        "interpretation": "Inspect mix/noise false controls, planted changes, support and matched "
        "repairs; constructed success cannot establish financial response or identity-change skill",
        "packet_readout_note": "D0 packet predictor is an untrained diagnostic; "
        "conditional slope head is the matched observable question for all three arms",
        "single_capability_seed": 61111,
        "financial_fits": 0,
    }
    write_json(output / "mechanism_result.json", result, immutable=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-episodes", type=int, default=4096)
    parser.add_argument("--evaluation-episodes", type=int, default=512)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    result = run(
        args.output.resolve(),
        training_episodes=args.training_episodes,
        evaluation_episodes=args.evaluation_episodes,
        steps=args.steps,
    )
    print(
        json.dumps({k: v for k, v in result.items() if k not in ("fits", "all_worlds")}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
