"""Seal or verify the new review package while preserving the original experiment."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .run import LEGACY, PROJECT, RUN, freeze, sha


def inventory():
    return {
        str(p.relative_to(RUN)): sha(p)
        for p in sorted(RUN.rglob("*"))
        if p.is_file() and p != RUN / "final_manifest.json"
    }


def verify():
    freeze()
    manifest = json.loads((RUN / "final_manifest.json").read_text())
    actual = inventory()
    assert actual == manifest["files"], "New-package run inventory/hash changed"
    for path, expected in manifest["external_files"].items():
        assert sha(PROJECT / path) == expected, path
    assert sha(LEGACY / "final_manifest.json") == manifest["original_manifest_sha256"]
    legacy = subprocess.run(
        [
            sys.executable,
            "-B",
            "code/research/seal_company_response_v3_1.py",
            "--verify",
        ],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(legacy.stdout)["status"] == "passed"
    return {
        "status": "passed",
        "run_files": len(actual),
        "external_files": len(manifest["external_files"]),
        "manifest_sha256": sha(RUN / "final_manifest.json"),
        "new_neural_optimizer_updates": 0,
        "original_seal_status": "passed",
    }


def seal():
    freeze()
    audit = json.loads((RUN / "verification.json").read_text())
    assert audit["status"] == "passed" and audit["regression_tests"] == 19
    assert (
        json.loads((RUN / "finalization_status.json").read_text())["phase"]
        == "complete_review_ready"
    )
    files = [
        *(Path(__file__).parent.glob("*.py")),
        PROJECT / "code/research/tests/test_response_persistence.py",
        PROJECT / "code/research/tests/test_response_persistence_uncertainty.py",
        PROJECT / "docs/experiments/E13.md",
        *(PROJECT / "docs/proposals/2026-11-14-response-persistence").glob("*.md"),
        *(PROJECT / "docs/research_examples/2026-11-14/response_persistence").glob("*"),
        *(PROJECT / "docs/research_examples/2026-11-14/method_review").glob("*"),
    ]
    files = [p for p in files if p.is_file()]
    snapshots = RUN / "final_source_snapshot"
    snapshots.mkdir(exist_ok=True)
    for path in files:
        if path.suffix == ".py":
            shutil.copyfile(path, snapshots / path.name)
    manifest = {
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": inventory(),
        "external_files": {str(p.relative_to(PROJECT)): sha(p) for p in sorted(files)},
        "original_manifest_sha256": sha(LEGACY / "final_manifest.json"),
        "authoritative_results": "financial_results_uncertainty_v2.json",
        "scope": "Package integrity; inspected development evidence, no new scientific qualification.",
    }
    (RUN / "final_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seal", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(seal() if args.seal else verify(), sort_keys=True))
