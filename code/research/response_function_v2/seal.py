"""Bind the completed qualification and preserve the failed first version."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from behavior_completion.seal import verify as previous_seals

from .common import CONFIG, DOCS, PROJECT, RUN, read, save, sha, utc

FAILED = PROJECT / "artifacts/research/response_function_qualification_2026-11-15_v1"


def inventory():
    return {
        str(p.relative_to(RUN)): sha(p)
        for p in sorted(RUN.rglob("*"))
        if p.is_file()
        and p != RUN / "final_manifest.json"
        and "__pycache__" not in p.parts
    }


def failed_integrity():
    manifest = read(FAILED / "freeze_manifest.json")
    for path, digest in manifest["files"].items():
        assert sha(FAILED / path) == digest, path
    actual = {
        str(p.relative_to(FAILED))
        for p in FAILED.rglob("*")
        if p.is_file() and p != FAILED / "freeze_manifest.json"
    }
    assert actual == set(manifest["files"])
    return len(actual)


def externals():
    files = [
        *Path(__file__).parent.glob("*.py"),
        *(PROJECT / "code/research/response_function").glob("*.py"),
        CONFIG,
        PROJECT / "config/modeling/response_function_qualification_2026-11-15.json",
        PROJECT / "code/research/tests/test_response_function_qualification.py",
        PROJECT / "code/research/tests/test_response_function_qualification_v2.py",
        PROJECT / "docs/experiments/E17.md",
        PROJECT / "docs/DECISION_LOG_2026-11-15_QUALIFICATION.md",
    ]
    for folder in (
        DOCS,
        PROJECT / "docs/research_examples/2026-11-15/response_function_qualification",
        PROJECT / "docs/proposals/2026-11-15-response-function-qualification",
    ):
        files.extend(p for p in folder.rglob("*") if p.is_file())
    return sorted(set(files))


def verify():
    manifest = read(RUN / "final_manifest.json")
    assert inventory() == manifest["files"], "Qualification archive changed"
    for key in ("external_files", "parent_manifests"):
        for path, digest in manifest[key].items():
            assert sha(PROJECT / path) == digest, path
    count = failed_integrity()
    old = previous_seals()
    assert old["status"] == "passed"
    return {
        "status": "passed",
        "scientific_qualification": "not_passed",
        "current_coder_updates": 16000,
        "total_coder_updates_both_versions": 32000,
        "verification_optimizer_updates": 0,
        "historical_student_updates": 0,
        "run_files": len(manifest["files"]),
        "external_files": len(manifest["external_files"]),
        "retained_failed_version_files": count,
        "all_four_previous_experiment_seals": "passed",
        "manifest_sha256": sha(RUN / "final_manifest.json"),
    }


def seal():
    assert not (RUN / "final_manifest.json").exists(), "Never replace a sealed run"
    assert read(RUN / "verification.json")["status"] == "passed"
    assert read(RUN / "unit_frame_verification.json")["status"] == "passed"
    assert read(RUN / "qualification_summary.json")["qualification"] == "not_passed"
    assert read(RUN / "campaign_status.json")["running"] == {}
    assert read(RUN / "campaign_status.json")["phase"] == "complete"
    assert read(RUN / "finalization_status.json")["workers_remaining"] == 0
    failed_integrity()
    files = externals()
    for source in files:
        if source.suffix in (".py", ".md", ".json"):
            target = RUN / "final_source_snapshot" / source.relative_to(PROJECT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    parents = [
        FAILED / "freeze_manifest.json",
        PROJECT
        / "artifacts/research/behavior_completion_2026-11-14_v1/final_manifest.json",
        PROJECT
        / "docs/research_examples/2026-11-15/conditional_response_design/seal.json",
    ]
    save(
        RUN / "final_manifest.json",
        {
            "sealed_at_utc": utc(),
            "files": inventory(),
            "external_files": {str(p.relative_to(PROJECT)): sha(p) for p in files},
            "parent_manifests": {str(p.relative_to(PROJECT)): sha(p) for p in parents},
            "scope": "corrected teacher qualification, inspected development; reliability gate not passed",
            "candidate_coder_updates_current": 16000,
            "candidate_coder_updates_all_versions": 32000,
            "discarded_profile_updates_all_versions": 240,
            "unit_optimizer_updates_all_versions": 34,
            "historical_student_updates": 0,
            "credential_files_included": False,
            "scientific_qualification": "not_passed",
            "main_student_campaign_authorized": False,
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
