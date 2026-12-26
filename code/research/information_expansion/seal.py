"""Bind this preparation and its dependencies; verification never fits models."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .common import PROJECT, RUN, load, sha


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
        *(Path(__file__).parent.glob("*.py")),
        PROJECT / "code/research/tests/test_information_expansion.py",
        PROJECT / "config/modeling/information_expansion_2026-11-14.json",
        PROJECT
        / "config/modeling/information_expansion_campaign_proposed_2026-11-14.json",
        PROJECT / "docs/experiments/E14.md",
        PROJECT / "docs/experiments/E14.md",
    ]
    for folder in (
        "docs/proposals/2026-11-14-information-expansion",
        "docs/research_examples/2026-11-14/information_expansion",
        "docs/research_examples/2026-11-14/information_review",
    ):
        files.extend(p for p in (PROJECT / folder).glob("*") if p.is_file())
    files.extend(PROJECT / r["path"] for r in load("fact_sources.json")["sources"])
    for path in (
        "data/processed/universe_current.parquet",
        "data/processed/prices/sp500_stocks.parquet",
        "data/processed/prices/market_context.parquet",
        "data/raw/response_v2/wiki_archive/quandl_wiki_prices.zip",
        "data/raw/response_v2/wiki_archive/candidate_histories_2010_2018_audit_only.parquet",
    ):
        files.append(PROJECT / path)
    return sorted(set(files))


def old_seals():
    results = {}
    for name, args in (
        (
            "company_response_v3_1",
            ["code/research/seal_company_response_v3_1.py", "--verify"],
        ),
        ("response_persistence", ["-m", "response_persistence.seal", "--verify"]),
    ):
        result = subprocess.run(
            [sys.executable, "-B", *args],
            cwd=PROJECT,
            text=True,
            capture_output=True,
            check=True,
        )
        results[name] = json.loads(result.stdout)
        assert results[name]["status"] == "passed"
    return results


def verify():
    manifest = load("final_manifest.json")
    assert inventory() == manifest["files"], "Run inventory/hash changed"
    for path, digest in manifest["external_files"].items():
        assert sha(PROJECT / path) == digest, path
    for path, digest in manifest["parent_manifests"].items():
        assert sha(PROJECT / path) == digest, path
    old = old_seals()
    return {
        "status": "passed",
        "run_files": len(manifest["files"]),
        "external_files": len(manifest["external_files"]),
        "manifest_sha256": sha(RUN / "final_manifest.json"),
        "old_seals": {k: v["status"] for k, v in old.items()},
        "full_candidate_neural_fits": 0,
        "disposable_profile_updates": 600,
        "verification_neural_updates": 0,
    }


def seal():
    assert not (RUN / "final_manifest.json").exists(), (
        "Use a new version; do not overwrite a sealed package"
    )
    assert load("verification.json")["status"] == "passed"
    assert load("finalization_status.json")["phase"] == "complete_review_ready"
    assert (
        load("finalization_status.json")["training_or_scoring_workers_remaining"] == 0
    )
    files = external_files()
    snapshot = RUN / "final_source_snapshot"
    for file in files:
        if file.suffix in (".py", ".md", ".json") and not str(
            file.relative_to(PROJECT)
        ).startswith("data/"):
            target = snapshot / file.relative_to(PROJECT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
    parents = [
        "artifacts/research/company_response_v3_1_2026-11-13_v1/final_manifest.json",
        "artifacts/research/response_persistence_2026-11-14_v1/final_manifest.json",
    ]
    manifest = {
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": inventory(),
        "external_files": {str(p.relative_to(PROJECT)): sha(p) for p in files},
        "parent_manifests": {p: sha(PROJECT / p) for p in parents},
        "authoritative_controls": "mask_filter_corrected_v2; population observable_controls.json, predictions and paired_controls.json",
        "scope": "Integrity of inspected private-development preparation; no new deployment/identity qualification",
        "credential_files_included": False,
        "full_candidate_neural_fits": 0,
        "disposable_profile_updates": 600,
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
