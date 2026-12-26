"""Seal the reviewed historical package or verify it without training or inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
RUN = PROJECT / "artifacts/research/company_response_v3_1_2026-11-13_v1"
REPORT = PROJECT / "docs/research_examples/2026-11-13/company_response_v3_1"
HELPERS = (
    "company_response_v3_1_delivery.py",
    "company_response_v3_1_diagnostics.py",
    "predict_company_response_v3_1.py",
    "audit_company_response_v3_1.py",
    "report_company_response_v3_1.py",
    "finish_company_response_v3_1.py",
    "evaluate_company_response_v3_1_display.py",
    "qualify_company_response_v3_filings.py",
    "seal_company_response_v3_1.py",
    "tests/test_company_response_v3_source.py",
)


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def inventory() -> dict[str, str]:
    return {
        str(path.relative_to(RUN)): sha(path)
        for path in sorted(RUN.rglob("*"))
        if path.is_file() and path != RUN / "final_manifest.json"
    }


def prerequisites() -> tuple[dict, dict]:
    audit = read(RUN / "verification.json")
    assert audit["status"] == "passed" and audit["full_parents"] == 30
    assert len(audit["score_files"]) == 117
    assert audit["score_replays"] == 468
    assert len(audit["input_only_panel_replays"]) == 28
    assert read(RUN / "finalization_status.json")["phase"] == "complete_review_ready"
    frozen = read(RUN / "frozen_dependencies.json")
    assert frozen["new_code_hash"] == audit["source_hash"]
    assert frozen["data_hash"] == audit["data_hash"]
    assert sha(RUN / "inputs_final/manifest.json") == frozen["feature_manifest_sha256"]
    for name, expected in frozen["files"].items():
        assert sha(PROJECT / name) == expected, name
    return audit, frozen


def seal() -> dict:
    audit, frozen = prerequisites()
    snapshots = RUN / "reporting_source_snapshot"
    snapshots.mkdir(exist_ok=True)
    helper_paths = [PROJECT / "code/research" / name for name in HELPERS]
    source_files, snapshot_files = {}, {}
    for path in helper_paths:
        destination = snapshots / path.name
        shutil.copyfile(path, destination)
        name = str(path.relative_to(PROJECT))
        source_files[name] = sha(path)
        assert sha(destination) == source_files[name]
        snapshot_files[name] = str(destination.relative_to(RUN))
    write(
        RUN / "reporting_source_manifest.json",
        {"files": source_files, "snapshots": snapshot_files},
    )
    documents = [
        PROJECT / "README.md",
        PROJECT / "docs/PROJECT_CHARTER.md",
        PROJECT / "docs/DECISION_LOG.md",
        PROJECT / "docs/experiments/E12.md",
        PROJECT / "docs/experiments/E12.md",
        *REPORT.glob("*"),
    ]
    design = PROJECT / "docs/proposals/2026-11-13-company-response"
    documents.extend(
        design / name
        for name in (
            "README.md",
            "DATA.md",
            "IMPLEMENTATION_CONTRACT.md",
        )
    )
    external = dict(frozen["files"])
    external.update(
        {
            str(path.relative_to(PROJECT)): sha(path)
            for path in (*helper_paths, *documents)
            if path.is_file()
        }
    )
    manifest = {
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_hash": audit["source_hash"],
        "data_hash": audit["data_hash"],
        "verification_sha256": sha(RUN / "verification.json"),
        "files": inventory(),
        "external_files": dict(sorted(external.items())),
        "scope": "Byte integrity of the reviewed package; no new scientific qualification.",
    }
    write(RUN / "final_manifest.json", manifest)
    return verify()


def verify() -> dict:
    audit, _ = prerequisites()
    manifest = read(RUN / "final_manifest.json")
    assert manifest["source_hash"] == audit["source_hash"]
    assert manifest["data_hash"] == audit["data_hash"]
    assert manifest["verification_sha256"] == sha(RUN / "verification.json")
    actual = inventory()
    assert set(actual) == set(manifest["files"]), "Run file inventory changed"
    for name, expected in manifest["files"].items():
        assert actual[name] == expected, name
    for name, expected in manifest["external_files"].items():
        assert sha(PROJECT / name) == expected, name
    return {
        "status": "passed",
        "run_files": len(actual),
        "external_files": len(manifest["external_files"]),
        "manifest_sha256": sha(RUN / "final_manifest.json"),
        "new_optimizer_updates": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--seal", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(seal() if args.seal else verify(), sort_keys=True))
