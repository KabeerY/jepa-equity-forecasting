"""Seal the completed student comparison once; verify later without mutations."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from response_function_v3.seal import verify as previous_seals

from .common import CONFIG, DOCS, PROJECT, PROPOSAL, RUN, read, save, sha, utc


def inventory():
    return {
        str(p.relative_to(RUN)): sha(p)
        for p in sorted(RUN.rglob("*"))
        if p.is_file()
        and p != RUN / "final_manifest.json"
        and "__pycache__" not in p.parts
    }


def external_files():
    files = [
        *Path(__file__).parent.glob("*.py"),
        CONFIG,
        PROJECT / "code/research/tests/test_response_student.py",
        PROJECT / "code/research/tests/test_response_student_readouts.py",
        PROJECT / "docs/experiments/E19.md",
        PROJECT / "docs/DECISION_LOG_2026-11-15_STUDENT.md",
    ]
    for folder in (DOCS, PROPOSAL):
        files.extend(p for p in folder.rglob("*") if p.is_file())
    return sorted(set(files))


def verify():
    manifest = read(RUN / "final_manifest.json")
    assert inventory() == manifest["files"], "Student archive changed"
    for category in ("external_files", "parent_files"):
        for path, digest in manifest[category].items():
            assert sha(PROJECT / path) == digest, path
    assert read(RUN / "final_verification.json")["status"] == "passed"
    assert read(RUN / "finalization_status.json")["workers_remaining"] == 0
    assert not read(RUN / "data_quality_audit/repaired/results.json")[
        "learned_target_positive"
    ]
    assert previous_seals()["status"] == "passed"
    return {
        "status": "passed",
        "scientific_result": "no learned-function target win; close tested auxiliary branch",
        "authoritative_response_results": "data_quality_audit/repaired/results.json",
        "student_optimizer_updates": 152160,
        "original_readout_updates": 24900,
        "convergence_updates_including_replay": 37350,
        "run_files": len(manifest["files"]),
        "external_files": len(manifest["external_files"]),
        "all_previous_seals": "passed",
        "verification_optimizer_updates": 0,
        "writes_to_run": 0,
        "manifest_sha256": sha(RUN / "final_manifest.json"),
    }


def seal():
    assert not (RUN / "final_manifest.json").exists(), "Never replace a sealed run"
    assert read(RUN / "finalization_status.json")["workers_remaining"] == 0
    for name in ("verification.json", "final_verification.json"):
        assert read(RUN / name)["status"] == "passed"
    for name in (
        "campaign_status.json",
        "evaluation_status.json",
        "head_convergence/status.json",
    ):
        assert read(RUN / name)["running"] == {}
    assert previous_seals()["status"] == "passed"
    sources = external_files()
    assert all(p.name not in (".env", "credentials.json") for p in sources)
    for source in sources:
        target = RUN / "final_source_snapshot" / source.relative_to(PROJECT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    parents = [
        PROJECT
        / "artifacts/research/response_function_repair_2026-11-15_v3/final_manifest.json"
    ]
    save(
        RUN / "final_manifest.json",
        {
            "sealed_at_utc": utc(),
            "files": inventory(),
            "external_files": {str(p.relative_to(PROJECT)): sha(p) for p in sources},
            "parent_files": {str(p.relative_to(PROJECT)): sha(p) for p in parents},
            "scientific_result": "no learned-target win; small fixed-target repaired-state signal",
            "authoritative_response_results": "data_quality_audit/repaired/results.json",
            "original_response_measurements": "retained and superseded after verified quote-basis repair",
            "marginal_forecast_measurements": "unchanged by quote correction",
            "student_optimizer_updates": 152160,
            "original_readout_updates": 24900,
            "convergence_updates_including_exact_replay": 37350,
            "disposable_profile_updates": 120,
            "unit_optimizer_updates": 60,
            "new_function_teacher_optimizer_updates": 0,
            "economic_identity_or_M6_qualification": False,
            "paid_data_or_compute": False,
            "agents_used": False,
            "credentials_included": False,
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
