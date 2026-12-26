"""Seal the completed comparison; verification performs no training or scoring."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from information_expansion.seal import verify as verify_input_package

from .common import CONFIG, DOCS, PROJECT, RUN, check_fit_contract, read, save, sha, utc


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
        PROJECT / "code/research/tests/test_behavior_completion.py",
        PROJECT / "code/research/tests/test_behavior_completion_outputs.py",
        CONFIG,
        PROJECT / "LATEST_MODEL.md",
        PROJECT / "docs/experiments/E15.md",
        PROJECT / "docs/DECISION_LOG_BEHAVIOR_COMPLETION_2026-11-14.md",
    ]
    for folder in (DOCS, PROJECT / "docs/proposals/2026-11-14-behavior-completion"):
        files.extend(p for p in folder.rglob("*") if p.is_file())
    return sorted(set(files))


def check_stage_contracts():
    check_fit_contract()
    for stage, filename, module in (
        ("baselines", "prefit_contract.json", "baselines.py"),
        ("probability", "stage_contract.json", "probability.py"),
        ("monitoring", "prefit_contract.json", "monitoring.py"),
        ("evaluation", "contract.json", "evaluate.py"),
    ):
        contract = read(RUN / stage / filename)
        assert contract["source_sha256"] == sha(Path(__file__).parent / module), stage
        assert read(RUN / stage / "complete.json")["status"] == "complete", stage
    evaluation = read(RUN / "evaluation/contract.json")
    assert evaluation["selection_source_sha256"] == sha(
        Path(__file__).parent / "selection.py"
    )


def verify():
    manifest = read(RUN / "final_manifest.json")
    assert inventory() == manifest["files"], "Run inventory/hash changed"
    for key in ("external_files", "parent_manifests"):
        for path, digest in manifest[key].items():
            assert sha(PROJECT / path) == digest, path
    check_stage_contracts()
    old = verify_input_package()
    assert old["status"] == "passed"
    return {
        "status": "passed",
        "manifest_sha256": sha(RUN / "final_manifest.json"),
        "run_files": len(manifest["files"]),
        "external_files": len(manifest["external_files"]),
        "candidate_parents": 30,
        "candidate_trajectory_updates": 1278540,
        "verification_neural_updates": 0,
        "all_three_previous_seals": "passed",
        "historical_and_inspected_development_only": True,
    }


def seal():
    assert not (RUN / "final_manifest.json").exists(), "Never overwrite a sealed run"
    assert read(RUN / "verification.json")["status"] == "passed"
    assert read(RUN / "replay_cache_verification.json")["status"] == "passed"
    campaign = read(RUN / "campaign_status.json")
    assert campaign["phase"] == "trained" and campaign["complete_parents"] == 30
    assert campaign["running"] == {} and campaign["error"] is None
    final = read(RUN / "finalization_status.json")
    assert final["phase"] == "complete_review_ready"
    assert final["training_or_scoring_workers_remaining"] == 0
    assert final["credential_scan_passed"] and final["env_private_and_ignored"]
    check_stage_contracts()
    assert verify_input_package()["status"] == "passed"
    files = external_files()
    for file in files:
        if file.suffix in (".py", ".md", ".json"):
            target = RUN / "final_source_snapshot" / file.relative_to(PROJECT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
    parents = [
        "artifacts/research/company_response_v3_1_2026-11-13_v1/final_manifest.json",
        "artifacts/research/response_persistence_2026-11-14_v1/final_manifest.json",
        "artifacts/research/information_expansion_2026-11-14_v1/final_manifest.json",
    ]
    save(
        RUN / "final_manifest.json",
        {
            "sealed_at_utc": utc(),
            "files": inventory(),
            "external_files": {str(p.relative_to(PROJECT)): sha(p) for p in files},
            "parent_manifests": {p: sha(PROJECT / p) for p in parents},
            "candidate_parents": 30,
            "candidate_trajectory_updates": 1278540,
            "disposable_preflight_updates": 824,
            "unit_optimizer_updates": 2,
            "scope": "Inspected historical development; no live, trading or economic-identity qualification",
            "credential_files_included": False,
            "runtime_receipts_outside_sealed_run": True,
            "archived_result_files": "existing numerical results retained",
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
