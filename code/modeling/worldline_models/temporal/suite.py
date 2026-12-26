from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from worldline_models.revision.data import object_hash, write_json
from worldline_models.revision.metrics import paired_block_interval

from .controls import repair
from .training import code_hash, evaluate, train


def run_suite(
    config: dict,
    dataset: Path,
    output: Path,
    *,
    device: str = "cpu",
    resume: bool = False,
    components: bool = True,
) -> dict:
    """Freeze the full queue, select using 2019-20, then export exploratory diagnostics."""
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "config_sha256": object_hash(config),
        "code_sha256": code_hash(),
        "components": components,
    }
    suite_path = output / "suite.json"
    if suite_path.exists():
        old = json.loads(suite_path.read_text())
        if not resume or old["identity"] != identity:
            raise ValueError("Suite already exists or identity changed; use a new directory")
    write_json(
        suite_path,
        {
            "identity": identity,
            "config": config,
            "status": "running",
            "selection_only_component_promotion": True,
        },
    )
    core_runs = []
    all_runs = []
    for seed in config["seeds"]:
        for arm in config["arms"]:
            folder = output / f"core_{arm}_{seed}"
            result = train(config, dataset, folder, arm, seed, device, resume=resume)
            core_runs.append((folder, result))
            all_runs.append((folder, result))
    scores = {
        arm: np.mean([r["best_selection"] for _, r in core_runs if r["identity"]["arm"] == arm])
        for arm in ("B", "D")
    }
    # Retain no-JEPA unless the predeclared practical threshold is exceeded on selection.
    chosen_arm = (
        "D" if scores["D"] < scores["B"] * (1 - config["practical_improvement_fraction"]) else "B"
    )
    component_decisions = []
    if components:
        variants = {
            "no_relation": {"relation": "none"},
            "set_relation": {"relation": "set"},
            "tcn": {"operator": "tcn"},
            "attention": {"operator": "attention"},
            "history64": {"history_sessions": 64},
        }
        initial_seed = config["seeds"][0]
        incumbent = next(
            r
            for _, r in core_runs
            if r["identity"]["seed"] == initial_seed and r["identity"]["arm"] == chosen_arm
        )
        for name, changes in variants.items():
            candidate = {**config, **changes}
            folder = output / f"{name}_{chosen_arm}_{initial_seed}"
            result = train(
                candidate, dataset, folder, chosen_arm, initial_seed, device, resume=resume
            )
            all_runs.append((folder, result))
            improvement = 1 - result["best_selection"] / incumbent["best_selection"]
            promoted = improvement >= config["practical_improvement_fraction"]
            component_decisions.append(
                {
                    "variant": name,
                    "arm": chosen_arm,
                    "selection_improvement": improvement,
                    "promoted_to_three_seeds": promoted,
                }
            )
            if promoted:
                for seed in config["seeds"][1:]:
                    folder = output / f"{name}_{chosen_arm}_{seed}"
                    result = train(
                        candidate, dataset, folder, chosen_arm, seed, device, resume=resume
                    )
                    all_runs.append((folder, result))
        # Re-encoding is a mandatory equally informed control, not conditionally promoted.
        for seed in config["seeds"]:
            candidate = {**config, "revision_mode": "reencode"}
            folder = output / f"reencode_B_{seed}"
            result = train(candidate, dataset, folder, "B", seed, device, resume=resume)
            all_runs.append((folder, result))
    write_json(
        output / "selection_decisions.json",
        {
            "core_selection_scores": scores,
            "incumbent_arm": chosen_arm,
            "component_screens": component_decisions,
            "diagnostic_outcomes_used_for_selection": False,
        },
    )
    # All parent candidates are frozen before any diagnostic forecast scoring in this suite.
    rows = []
    for folder, manifest in all_runs:
        result = evaluate(dataset, folder, device=device, allow_exploratory=True)
        for score in result["scores"]:
            rows.append(
                {
                    "run": folder.name,
                    "arm": manifest["identity"]["arm"],
                    "seed": manifest["identity"]["seed"],
                    "best_epoch": manifest["best_epoch"],
                    "kind": "core" if folder.name.startswith("core_") else "component",
                    **score,
                }
            )
    for folder, manifest in core_runs:
        for rescue in (False, True):
            result = repair(dataset, folder, rescue=rescue, allow_exploratory=True, resume=resume)
            for score in result["scores"]:
                rows.append(
                    {
                        "run": folder.name,
                        "arm": manifest["identity"]["arm"],
                        "seed": manifest["identity"]["seed"],
                        "best_epoch": result["best_epoch"],
                        "kind": "history_rescue" if rescue else "head_repair",
                        "mode": "revised",
                        **score,
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "scores.csv", index=False)
    comparisons = []
    # Dates, not assets or seeds, are the resampling units. Average losses across matched seeds.
    for kind in ("head_repair", "history_rescue", "joint"):
        for candidate, reference in (("D", "B"), ("C", "A"), ("B", "A")):
            if kind == "joint" and {candidate, reference} != {"D", "B"}:
                continue
            groups = {}
            for arm in (candidate, reference):
                arrays = []
                for seed in config["seeds"]:
                    folder = output / f"core_{arm}_{seed}"
                    path = folder / (
                        "evaluation_exploratory/revised_scores.parquet"
                        if kind == "joint"
                        else f"{kind}/scores.parquet"
                    )
                    f = pd.read_parquet(path).set_index(["split", "origin_index"])
                    arrays.append(f.pinball.rename(str(seed)))
                aligned = pd.concat(arrays, axis=1)
                if aligned.isna().any().any():
                    raise ValueError("Seed forecasts have mismatched support")
                groups[arm] = aligned.mean(axis=1)
            for split in ("selection", "diagnostic"):
                a, b = groups[candidate].loc[split], groups[reference].loc[split]
                if not a.index.equals(b.index):
                    raise ValueError("Paired arm support differs")
                for block in config["bootstrap_blocks_sessions"]:
                    interval = paired_block_interval(
                        (a - b).to_numpy(),
                        a.index.to_numpy(),
                        block,
                        config["bootstrap_repetitions"],
                        config["seeds"][0],
                    )
                    comparisons.append(
                        {
                            "kind": kind,
                            "candidate": candidate,
                            "reference": reference,
                            "split": split,
                            "relative_improvement": float(1 - a.mean() / b.mean()),
                            **interval,
                        }
                    )
    write_json(
        output / "comparisons.json",
        {
            "comparisons": comparisons,
            "uncertainty": "seed-averaged paired date blocks; seeds are not independent markets",
        },
    )
    result = {
        "identity": identity,
        "config": config,
        "status": "complete",
        "neural_runs": len(all_runs),
        "head_control_runs": 2 * len(core_runs),
        "incumbent_arm": chosen_arm,
        "component_decisions": component_decisions,
        "calibration_scored": False,
        "all_results_exploratory": True,
    }
    write_json(suite_path, result)
    return result
