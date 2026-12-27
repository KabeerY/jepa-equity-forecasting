"""One local worker, finite declared comparisons, immutable stage receipts."""

from __future__ import annotations

import argparse
import fcntl
import os
import shutil

import numpy as np

from .common import CONFIG, PROJECT, RUN, SOURCE, read, save, sha, utc
from . import fit


CORE_FILES = [
    PROJECT / "code/research/worldline_final" / name
    for name in (
        "common.py",
        "data.py",
        "facts.py",
        "source.py",
        "model.py",
        "distributions.py",
        "metrics.py",
        "training.py",
        "fit.py",
        "campaign.py",
    )
] + [
    CONFIG,
    RUN / "data_manifest.json",
    RUN / "normalization.json",
    RUN / "target_normalization.json",
    SOURCE / "manifest.json",
    PROJECT
    / "docs/research_examples/2026-11-16/final_campaign/IMPLEMENTATION_CONTRACT.md",
]


def freeze():
    assert (RUN / "F0/PASS.json").exists()
    authorization = read(RUN / "authorization.json")
    assert authorization["maximum_phase1_parents_before_reuse"] == 48
    for path, digest in authorization["proposal_files"].items():
        assert sha(PROJECT / path) == digest, path
    target = RUN / "implementation_freeze.json"
    assert not target.exists(), "Implementation is already frozen"
    from information_expansion import dataset, panel
    from worldline_models import company_features_v3

    paths = CORE_FILES + [
        dataset.__file__,
        panel.__file__,
        company_features_v3.__file__,
    ]
    from pathlib import Path

    paths = [Path(path) for path in paths]
    files = {str(p.relative_to(PROJECT)): sha(p) for p in paths}
    for path in paths:
        out = RUN / "source_snapshot" / path.relative_to(PROJECT)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out)
    save(
        target,
        {
            "at": utc(),
            "files": files,
            "parents_before_freeze": 0,
            "new_modules_must_be_frozen_before_their_first_evaluation": True,
            "later_observed_outcomes_used_for_design": False,
        },
    )
    print({"training_implementation_frozen": True, "files": len(files)}, flush=True)


def verify_freeze():
    for path, digest in read(RUN / "implementation_freeze.json")["files"].items():
        assert sha(PROJECT / path) == digest, f"Frozen implementation changed: {path}"


def record(stage, fields):
    path = RUN / "stages" / (stage + ".json")
    assert not path.exists(), f"Immutable stage receipt exists: {stage}"
    save(path, {"at": utc(), "stage": stage, **fields})
    print({"stage_completed": stage, **fields}, flush=True)


def snapshot(stage, items):
    out = []
    for item in items:
        name = fit.parent_id(item)
        source = RUN / "parents" / name
        folder = RUN / "stage_checkpoints" / stage / name
        folder.mkdir(parents=True, exist_ok=True)
        for filename in ("best_serving.pt", "best_response.pt", "status.json"):
            destination = folder / filename
            assert not destination.exists()
            shutil.copy2(source / filename, destination)
        out.append(
            {
                "name": name,
                "identity": item,
                "status": read(source / "status.json"),
                "checkpoint_hashes": {
                    f: sha(folder / f) for f in ("best_serving.pt", "best_response.pt")
                },
            }
        )
    return out


def should_extend(groups, at, threshold=0.005):
    """Either frozen selector can justify a common extension; never latent loss."""
    reasons = []
    for label, statuses in groups.items():
        for criterion in ("serving_score", "response_score"):
            curves = [[r[criterion] for r in s["curves"][:at]] for s in statuses[:3]]
            assert all(len(curve) == at for curve in curves)
            means = np.mean(curves, axis=0)
            earlier = float(np.min(means[: at - 2]))
            recent = float(np.min(means[at - 2 : at]))
            if recent <= float(np.min(means)) and recent <= earlier * (1 - threshold):
                reasons.append(
                    {
                        "arm": label,
                        "criterion": criterion,
                        "before": earlier,
                        "latest_two_best": recent,
                        "relative_gain": (earlier - recent) / earlier,
                    }
                )
    return reasons


def run_group(stage, arms, minimum=12):
    cfg = read(CONFIG)
    all_items = [item for group in arms.values() for item in group]
    completed = []
    for item in all_items:
        path = RUN / "parents" / fit.parent_id(item) / "status.json"
        if path.exists():
            completed.append(read(path)["completed_passes"])
    at = min(cfg["max_passes"], max([minimum] + completed))
    decisions = []
    while True:
        statuses = {}
        for label, items in arms.items():
            statuses[label] = []
            for item in items:
                device = "mps"
                probe = read(RUN / "F0/PASS.json").get(
                    item["spec"]["backbone"] + "_probe", {}
                )
                if probe.get("qualified_device") == "cpu":
                    device = "cpu"
                result = fit.train_to(item, at, stage, device=device)
                if result["status"] == "paused":
                    return None
                statuses[label].append(result)
        reasons = should_extend(statuses, at, cfg["extension_relative_improvement"])
        decisions.append(
            {
                "passes": at,
                "extension_reasons": reasons,
                "at_cap": at == cfg["max_passes"],
            }
        )
        save(
            RUN / "stages" / (stage + "_progress.json"),
            {
                "at": utc(),
                "decisions": decisions,
                "matched_passes": at,
                "status": "running",
            },
        )
        if not reasons or at >= cfg["max_passes"]:
            break
        at += cfg["extension_passes"]
    return {
        "parents": snapshot(stage, all_items),
        "extension_decisions": decisions,
        "matched_passes": at,
        "later_outcomes_used": False,
    }


def mean_best(parents, criterion):
    return float(np.mean([parent["status"]["best"][criterion] for parent in parents]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument(
        "--through", choices=("F1", "F2", "F3", "F5", "F6"), default="F5"
    )
    args = parser.parse_args()
    if args.freeze:
        freeze()
        return
    verify_freeze()
    lock = (RUN / "worker.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.write(str(os.getpid()))
    lock.flush()
    fit.install_signal_handlers()
    cfg = read(CONFIG)
    seeds = cfg["seeds"][:3]

    def existing(stage):
        path = RUN / "stages" / (stage + ".json")
        return read(path) if path.exists() else None

    def execute(stage, arms, minimum=12):
        result = existing(stage)
        if result:
            return result
        result = run_group(stage, arms, minimum)
        if result is None:
            return None
        record(stage, result)
        return result

    f1 = execute(
        "F1",
        {view: [fit.identity(view, "SUP", s) for s in seeds] for view in ("R", "X")},
    )
    if f1 is None or args.through == "F1":
        return
    view_path = RUN / "selections/F1_view.json"
    if view_path.exists():
        view_selection = read(view_path)
    else:
        scores = {
            view: mean_best(
                [p for p in f1["parents"] if p["identity"]["view"] == view],
                "response_score",
            )
            for view in ("R", "X")
        }
        view = (
            "R"
            if scores["R"] <= scores["X"] * (1 + cfg["relative_selection_tie"])
            else "X"
        )
        view_selection = {
            "view": view,
            "response_scores": scores,
            "selection_year": 2019,
            "preference_within_half_percent": "R",
            "at": utc(),
        }
        save(view_path, view_selection)
    view = view_selection["view"]
    f2 = execute(
        "F2",
        {
            arm: [fit.identity(view, arm, s) for s in seeds]
            for arm in ("SUP", "FIXED", "MARKET_JEPA", "PRIOR_JEPA")
        },
        f1["matched_passes"],
    )
    if f2 is None or args.through == "F2":
        return
    f3 = execute(
        "F3",
        {
            backbone: [fit.identity(view, "SUP", s, backbone) for s in seeds]
            for backbone in ("attention", "gru", "tcn")
        },
        f2["matched_passes"],
    )
    if f3 is None or args.through == "F3":
        return
    # No F4 configuration is automatically entitled to a fit. A measured,
    # pre-fit justification would be an append-only separate decision receipt.
    if not existing("F4"):
        record(
            "F4",
            {
                "configurations_fit": 0,
                "reason": "No demonstrated approximation or memory limitation justifies changing geometry; operator controls are retained. Wider models are not inferred to be superior.",
                "512_support_limit": "The required 2024 refit's 2023 calibration cannot supply mature 512-session post-gap origins.",
                "later_outcomes_used": False,
            },
        )
    jepa_scores = {
        arm: mean_best(
            [p for p in f2["parents"] if p["identity"]["objective"] == arm],
            "response_score",
        )
        for arm in ("MARKET_JEPA", "PRIOR_JEPA")
    }
    chosen = min(
        jepa_scores,
        key=lambda key: (jepa_scores[key], ("MARKET_JEPA", "PRIOR_JEPA").index(key)),
    )
    choice_path = RUN / "selections/JEPA_validation.json"
    if not choice_path.exists():
        save(
            choice_path,
            {
                "objective": chosen,
                "view": view,
                "response_scores": jepa_scores,
                "chosen_from": "F2 immutable 2019 validation snapshots",
                "at": utc(),
            },
        )
    else:
        assert read(choice_path)["objective"] == chosen
    # The extra two seeds receive the common budget determined by first-three
    # paired curves; they never choose a new objective or information view.
    f5 = execute(
        "F5",
        {
            arm: [fit.identity(view, arm, s) for s in cfg["seeds"]]
            for arm in ("SUP", "FIXED", chosen)
        },
        max(f2["matched_passes"], f3["matched_passes"]),
    )
    if f5 is None:
        return
    save(
        RUN / "training_complete.json",
        {
            "at": utc(),
            "selected_view": view,
            "JEPA": chosen,
            "parent_count": len(read(RUN / "parent_ledger.json")["parents"]),
            "all_parent_weights_saved": True,
            "forecast_and_M6_evaluation": "separate frozen component; pending until receipts exist",
            "phase2_authorized": False,
        },
    )
    if args.through == "F6":
        from .evaluation import main as evaluate

        evaluate()


if __name__ == "__main__":
    main()
