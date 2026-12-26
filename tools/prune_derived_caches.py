"""Evict explicitly allowed, reconstructible final-study arrays; never weights/data.

Default is a read-only plan. --apply verifies every array against its original
receipt and journals its full metadata before unlinking the array and receipt.
The receipt must also leave the cache path because the frozen loader treats its
presence as proof that the array exists. Original scientific seals are not edited.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = "artifacts/research/worldline_final_2026-11-16_v1"
BUILD = "artifacts/research/worldline_final_build_2026-11-17_v1/folds"


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def allowed_roots(root: Path) -> list[Path]:
    return [root / FINAL / "features", root / FINAL / "states"] + [
        root / BUILD / fold / "features"
        for fold in ("annual_2024", "annual_2025", "annual_2026", "serving")
    ]


def write_manifest(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def plan(root: Path) -> dict:
    root = root.resolve()
    entries = []
    for folder in allowed_roots(root):
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*.npy")):
            if path.is_symlink() or not path.resolve().is_relative_to(folder):
                raise ValueError("Cache path must be an ordinary contained file")
            receipt = path.with_suffix(".json")
            if not receipt.is_file() or receipt.is_symlink():
                continue
            meta = json.loads(receipt.read_text())
            kind = "encoder_outputs" if "states" in path.relative_to(root).parts else "historical_feature_matrix"
            if kind == "encoder_outputs":
                valid = meta.get("encoder_only") is True and meta.get("future_labels_or_conditions_read") is False and bool(meta.get("checkpoint_sha256"))
            else:
                valid = meta.get("information") == "known issue inputs only; fixed summaries, not full raw histories" and bool(meta.get("data_manifest_sha256"))
            sha = meta.get("sha256", "")
            if not valid or len(sha) != 64:
                raise ValueError(f"Unrecognized cache contract: {path.relative_to(root)}")
            stat = path.stat()
            entries.append({
                "path": str(path.relative_to(root)), "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns, "sha256": sha, "kind": kind,
                "receipt_path": str(receipt.relative_to(root)),
                "receipt_sha256": digest(receipt), "original_receipt": meta,
                "status": "planned",
            })
    return {
        "schema": "worldline.cache_eviction.v1", "created_at": datetime.now(UTC).isoformat(),
        "scope": "Derived feature/encoder caches only. Retain every checkpoint, source array, prediction, score, original seal and selected delivery.",
        "recovery": "Rebuild from original feature/state-cache code, retained source/normalization and checkpoint. Hardware/precision can affect bitwise regeneration. Original full-study seals are incomplete until evicted bytes are restored; serving delivery is unaffected.",
        "entries": entries, "planned_bytes": sum(row["bytes"] for row in entries),
    }


def apply(root: Path, manifest: dict, journal: Path) -> None:
    root = root.resolve()
    permitted = allowed_roots(root)
    if journal.exists():
        raise FileExistsError("Use a fresh journal; never overwrite an eviction record")
    write_manifest(journal, manifest)
    for row in manifest["entries"]:
        path = root / row["path"]
        receipt = root / row["receipt_path"]
        if path.suffix != ".npy" or path.is_symlink() or not any(path.resolve().is_relative_to(p) for p in permitted):
            raise ValueError("Deletion is outside the explicit cache allowlist")
        if receipt != path.with_suffix(".json") or receipt.is_symlink():
            raise ValueError("Invalid cache receipt path")
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"] or digest(receipt) != row["receipt_sha256"]:
            raise ValueError(f"Cache changed or does not match its scientific receipt: {row['path']}")
        row["status"] = "verified_before_eviction"
        write_manifest(journal, manifest)
        path.unlink()
        receipt.unlink()
        row["status"] = "evicted"
        row["evicted_at"] = datetime.now(UTC).isoformat()
        write_manifest(journal, manifest)
        print(f"Evicted {row['bytes'] / 2**20:.1f} MiB: {row['path']}", flush=True)
    manifest["completed_at"] = datetime.now(UTC).isoformat()
    manifest["evicted_bytes"] = sum(row["bytes"] for row in manifest["entries"] if row["status"] == "evicted")
    write_manifest(journal, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--journal", type=Path)
    args = parser.parse_args()
    value = plan(ROOT)
    print(f"Eligible derived caches: {len(value['entries'])}; {value['planned_bytes'] / 2**30:.2f} GiB", flush=True)
    if args.apply:
        if not args.journal:
            parser.error("--apply requires a new --journal path")
        apply(ROOT, value, args.journal)


if __name__ == "__main__":
    main()
