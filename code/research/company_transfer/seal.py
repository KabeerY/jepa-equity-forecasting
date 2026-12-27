"""Seal this version once; subsequently verify all identities without writes."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from response_student.seal import verify as previous_seals

from .common import CONFIG, PROJECT, RUN, SOURCE, STUDENT, read, save, sha, utc
from .learning import assert_contract


def inventory():
    return {str(p.relative_to(RUN)): sha(p) for p in sorted(RUN.rglob("*")) if p.is_file() and p != RUN / "final_manifest.json" and "__pycache__" not in p.parts}


def mismatches(root, entries):
    errors = []
    for name, digest in entries.items():
        path = root / name
        if not path.is_file():
            errors.append("missing: " + name)
        elif sha(path) != digest:
            errors.append("changed: " + name)
    return errors


def external_files():
    files = list(Path(__file__).parent.glob("*.py"))
    files += [CONFIG, PROJECT / "code/research/tests/test_company_transfer.py", PROJECT / "docs/experiments/E20.md", PROJECT / "docs/DECISION_LOG_2026-11-16_TRANSFER.md"]
    for folder in (PROJECT / "docs/research_examples/2026-11-16/company_transfer", PROJECT / "docs/proposals/2026-11-15-company-transfer"):
        files += [p for p in folder.rglob("*") if p.is_file()]
    return sorted(set(files))


def check_source():
    source = read(SOURCE / "manifest.json")
    assert not mismatches(SOURCE, source["outputs"]), "Repaired source arrays changed"
    assert not mismatches(PROJECT, source["references"]), "Repaired source evidence/base changed"
    return source


def verify():
    manifest = read(RUN / "final_manifest.json")
    assert inventory() == manifest["files"], "Transfer run inventory or values changed"
    for category in ("external_files", "parent_files"):
        errors = mismatches(PROJECT, manifest[category])
        assert not errors, errors[:10]
    assert_contract()
    check_source()
    assert previous_seals()["status"] == "passed"
    assert read(RUN / "finalization_status.json")["workers_remaining"] == 0
    audit = read(RUN / "audit.json")
    assert audit["total_neural_parent_optimizer_updates"] == manifest["neural_parent_optimizer_updates"]
    return {"status": "passed", "manifest_sha256": sha(RUN / "final_manifest.json"), "run_files": len(manifest["files"]), "external_files": len(manifest["external_files"]), "parent_files": len(manifest["parent_files"]), "all_previous_seals": "passed", "neural_parent_optimizer_updates": audit["total_neural_parent_optimizer_updates"], "verification_optimizer_updates": 0, "writes_to_run": 0, "primary_JEPA_transfer_criterion_pass": read(RUN / "results.json")["primary_JEPA_transfer_criterion_pass"], "running_training_workers": 0}


def seal():
    assert not (RUN / "final_manifest.json").exists(), "Never replace a sealed run"
    assert_contract()
    source = check_source()
    assert previous_seals()["status"] == "passed"
    assert read(RUN / "finalization_status.json")["workers_remaining"] == 0
    assert read(RUN / "campaign_complete.json")["all_children_waited"]
    assert not read(RUN / "runtime_status.json")["running"]
    assert read(RUN / "replay_verification.json")["cases"] == 72
    assert read(RUN / "audit.json")["paired_update_budgets_match"]
    for relative, digest in read(RUN / "data_manifest.json")["files"].items():
        assert sha(RUN / relative) == digest, relative
    # The verifier must reject an incorrect expected identity. This self-check
    # changes no real file and does not weaken the existing parent inventories.
    assert not mismatches(PROJECT, {str(CONFIG.relative_to(PROJECT)): sha(CONFIG)})
    assert mismatches(PROJECT, {str(CONFIG.relative_to(PROJECT)): "0" * 64})
    files = external_files()
    assert all(p.name not in (".env", "credentials.json") for p in files)
    for path in files:
        target = RUN / "final_source_snapshot" / path.relative_to(PROJECT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    parent_paths = {STUDENT / "final_manifest.json", SOURCE / "manifest.json", SOURCE / "dependency_audit.json"}
    parent_paths.update(SOURCE / name for name in source["outputs"])
    result, audit = read(RUN / "results.json"), read(RUN / "audit.json")
    save(RUN / "final_manifest.json", {
        "sealed_at_utc": utc(), "files": inventory(),
        "external_files": {str(p.relative_to(PROJECT)): sha(p) for p in files},
        "parent_files": {str(p.relative_to(PROJECT)): sha(p) for p in sorted(parent_paths)},
        "scientific_result": "No established advantage for this market-view JEPA pretraining/cash-generation transfer recipe",
        "primary_JEPA_transfer_criterion_pass": result["primary_JEPA_transfer_criterion_pass"],
        "neural_parent_optimizer_updates": audit["total_neural_parent_optimizer_updates"],
        "disposable_preflight_optimizer_updates": 123, "new_function_teacher_optimizer_updates": 0,
        "economic_identity_or_M6_qualified": False, "paid_data_or_compute": False, "agents_used": False,
        "original_serving_changed": False, "reserved_2021_numeric_read": False,
        "coordinates_and_source_unit_repairs_retained": True, "automatic_followon_campaign": False,
        "future_verification_contract": "Read-only hashes and parent-seal checks; replay CLI opens only saved inputs and parameters",
    })
    return verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seal", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(seal() if args.seal else verify(), sort_keys=True))
