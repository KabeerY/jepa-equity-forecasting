"""Seal this repair once, or verify it read-only without training or rescoring."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from response_function_v2.seal import verify as previous_seals

from .common import BASE, CONFIG, DOCS, PROJECT, PROPOSAL, RUN, read, save, sha, utc


def inventory():
    return {
        str(path.relative_to(RUN)): sha(path)
        for path in sorted(RUN.rglob("*"))
        if path.is_file()
        and path != RUN / "final_manifest.json"
        and "__pycache__" not in path.parts
    }


def external_files():
    files = [
        *Path(__file__).parent.glob("*.py"),
        CONFIG,
        PROJECT / "code/research/tests/test_response_function_repair.py",
        PROJECT / "code/research/tests/test_response_function_adaptation.py",
        PROJECT / "docs/experiments/E18.md",
        PROJECT / "docs/DECISION_LOG_2026-11-15_REPAIR.md",
    ]
    for folder in (DOCS, PROPOSAL):
        files.extend(p for p in folder.rglob("*") if p.is_file())
    return sorted(set(files))


def parents():
    review = (
        PROJECT
        / "docs/research_examples/2026-11-15/response_function_qualification_review"
    )
    files = [
        BASE / "final_manifest.json",
        PROJECT
        / "docs/research_examples/2026-11-15/conditional_response_design/seal.json",
        review / "REVIEW_SHA256SUMS.txt",
    ]
    files.extend(
        review / line.split(maxsplit=1)[1]
        for line in (review / "REVIEW_SHA256SUMS.txt").read_text().splitlines()
    )
    return files


def verify():
    manifest = read(RUN / "final_manifest.json")
    assert inventory() == manifest["files"], "Repair archive inventory changed"
    for group in ("external_files", "parent_files"):
        for path, digest in manifest[group].items():
            assert sha(PROJECT / path) == digest, path
    assert read(RUN / "verification.json")["status"] == "passed"
    assert read(RUN / "finalization_status.json")["workers_remaining"] == 0
    assert manifest["scientific_neural_teacher_qualification"] == "not_passed"
    assert not manifest["historical_student_campaign_started"]
    old = previous_seals()
    assert old["status"] == "passed"
    return {
        "status": "passed",
        "scientific_neural_teacher_qualification": "not_passed",
        "statistical_control_status": "StageB-only pilot pass, not replicated or selected",
        "run_files": len(manifest["files"]),
        "external_files": len(manifest["external_files"]),
        "parent_files": len(manifest["parent_files"]),
        "teacher_optimizer_updates": 12000,
        "historical_student_updates": 0,
        "verification_optimizer_updates": 0,
        "writes_to_run": 0,
        "previous_v2_failed_v1_and_all_four_previous_experiment_seals": "passed",
        "manifest_sha256": sha(RUN / "final_manifest.json"),
    }


def seal():
    assert not (RUN / "final_manifest.json").exists(), "Never replace a sealed run"
    assert read(RUN / "verification.json")["status"] == "passed"
    assert read(RUN / "qualification_summary.json")["qualification"] == "not_passed"
    for phase in ("stage_a", "stage_b", "stage_b_evaluation"):
        assert read(RUN / phase / "complete.json")["status"] == "complete"
    assert read(RUN / "stage_b/status.json")["running"] == {}
    assert read(RUN / "finalization_status.json")["workers_remaining"] == 0
    assert previous_seals()["status"] == "passed"
    sources = external_files()
    assert all(path.name not in (".env", "credentials.json") for path in sources)
    for source in sources:
        target = RUN / "final_source_snapshot" / source.relative_to(PROJECT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    save(
        RUN / "final_manifest.json",
        {
            "sealed_at_utc": utc(),
            "files": inventory(),
            "external_files": {str(p.relative_to(PROJECT)): sha(p) for p in sources},
            "parent_files": {str(p.relative_to(PROJECT)): sha(p) for p in parents()},
            "scientific_neural_teacher_qualification": "not_passed",
            "statistical_control_status": "quadratic10debiasS1 passes StageB only; no promotion",
            "scope": "focused teacher instrument repair; inspected development, no new issued forecaster",
            "teacher_optimizer_updates": 12000,
            "discarded_profile_updates_both_preflights": 240,
            "unit_optimizer_updates_both_preflights": 34,
            "historical_student_updates": 0,
            "historical_student_campaign_started": False,
            "credential_files_included": False,
            "automatic_followon_campaign": False,
        },
    )
    return verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seal", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(seal() if args.seal else verify(), sort_keys=True))
