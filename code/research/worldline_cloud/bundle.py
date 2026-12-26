"""Allowlisted private transport with exact earlier-input equivalence receipts."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import zipfile

import numpy as np
import torch

from worldline_final import fit
from worldline_final.common import PROJECT, RUN, SOURCE, CONFIG, read, save, sha, utc
from worldline_final.data import Dataset

OUT = PROJECT / "output/cloud_campaign"
STAGE = OUT / "package/project"
ARRAYS = ("stock", "context", "facts", "facts_publication_age",
          "facts_period_age", "filing_memory", "loading_counts")


def build():
    STAGE.mkdir(parents=True, exist_ok=False)
    source_meta = read(SOURCE / "manifest.json")
    length = sum(s <= "2019-12-31" for s in source_meta["sessions"])
    assert not any(s.startswith("2021") for s in source_meta["sessions"])
    files, equivalence = {}, []

    def put(path):
        relative = path.relative_to(PROJECT)
        target = STAGE / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        files[str(relative)] = {"sha256": sha(target), "bytes": target.stat().st_size,
                                "source_sha256": sha(path), "operation": "exact copy"}

    def prefix(path, relative):
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        assert value.shape[0] == len(source_meta["sessions"])
        target = STAGE / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, value[:length])
        np.testing.assert_array_equal(np.load(target, mmap_mode="r"), value[:length])
        files[str(relative)] = {"sha256": sha(target), "bytes": target.stat().st_size,
                                "source_sha256": sha(path), "operation": "exact time prefix",
                                "prefix_sessions": length, "source": str(path.relative_to(PROJECT))}
        equivalence.append(str(relative))

    for relative, digest in read(RUN / "implementation_freeze.json")["files"].items():
        path = PROJECT / relative
        assert sha(path) == digest, relative
        put(path)
    # Source code only: never copy .env, caches, notebooks, logs, or checkpoints.
    for folder in ("code/research/worldline_final", "code/research/worldline_cloud",
                   "code/research/information_expansion", "code/modeling/worldline_models"):
        for path in (PROJECT / folder).rglob("*.py"):
            put(path)
    put(PROJECT / "code/research/qualify_company_response_v3_filings.py")
    put(RUN / "F0/PASS.json")
    put(RUN / "implementation_freeze.json")
    for name in ARRAYS:
        prefix(SOURCE / (name + ".npy"), RUN.relative_to(PROJECT) / "transport/source" / (name + ".npy"))
    for name in ("stock", "context", "facts", "prior"):
        prefix(RUN / "normalized" / (name + ".npy"), RUN.relative_to(PROJECT) / "normalized" / (name + ".npy"))
    prefix(RUN / "physical/prior.npy", RUN.relative_to(PROJECT) / "physical/prior.npy")
    for fold in ("fit", "select"):
        for path in (RUN / "data" / fold).iterdir():
            if path.suffix in (".npy", ".json"):
                put(path)
    jobs = {str(gpu): {"gpu": gpu, "jobs": []} for gpu in (0, 1)}
    for gpu, backbone in enumerate(("gru", "tcn")):
        for seed in read(CONFIG)["seeds"][:3]:
            item = fit.identity("R", "SUP", seed, backbone)
            parent = fit.parent_id(item)
            assert parent not in read(RUN / "parent_ledger.json")["parents"]
            jobs[str(gpu)]["jobs"].append({"parent": parent, "identity": item,
                                          "passes": 12, "stage": "F3"})
    for gpu, value in jobs.items():
        path = STAGE / ("jobs_gpu" + gpu + ".json")
        save(path, value)
        files[path.name] = {"sha256": sha(path), "bytes": path.stat().st_size,
                            "operation": "frozen queued-parent assignment"}
    reference = []
    for fold in ("fit", "select"):
        data = Dataset(fold, "R")
        candidates = np.flatnonzero(data.data["role"] == ("fit" if fold == "fit" else "issuer_validation"))
        for seed in (171173, 171174):
            rows = np.random.default_rng(seed).choice(candidates, 8, replace=False)
            assert np.max(data.data["issue"][rows]) < length
            reference.append({"fold": fold, "rows": rows,
                              "batch": data.batch(rows), "future": data.future(rows)})
    path = STAGE / "transport_reference.pt"
    torch.save(reference, path)
    files[path.name] = {"sha256": sha(path), "bytes": path.stat().st_size,
                        "operation": "original-loader comparison inputs; no fitted weights"}
    manifest = {"created": utc(), "version": "worldline_private_kaggle_2026-11-17_v1",
                "purpose": "private noncommercial compute on derived fit/2019 model inputs",
                "transport_scope": "Derived fit and 2019 selection inputs only",
                "source_arrays": list(ARRAYS), "prefix_sessions": length,
                "numerical_source_end": "2019-12-31", "folds": ["fit", "select"],
                "financial_account_or_credential_data": False,
                "raw_publisher_files_or_credentials": False,
                "calibration_or_later_evaluation_arrays": False,
                "source_entitlement_claim": "No expanded source entitlement or public redistribution is claimed; private derived-input compute only.",
                "original_data_manifest_sha256": sha(RUN / "data_manifest.json"),
                "original_implementation_freeze_sha256": sha(RUN / "implementation_freeze.json"),
                "exact_prefix_arrays_verified": equivalence, "files": files}
    save(STAGE / "transport_manifest.json", manifest)
    save(OUT / "BATCH1_ASSIGNMENTS.json", jobs)
    zip_path = OUT / "worldline_private_cloud_v1.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(STAGE.rglob("*")):
            if path.is_file():
                archive.write(path, str(Path("project") / path.relative_to(STAGE)))
    save(OUT / "PACKAGE_RECEIPT.json", {"at": utc(), "zip": str(zip_path),
         "zip_sha256": sha(zip_path), "compressed_bytes": zip_path.stat().st_size,
         "uncompressed_bytes": sum(v["bytes"] for v in files.values()),
         "transport_manifest_sha256": sha(STAGE / "transport_manifest.json"),
         "file_count": len(files), "parents": 6, "earlier_array_prefixes": len(equivalence)})
    print(json.dumps(read(OUT / "PACKAGE_RECEIPT.json"), indent=2), flush=True)


if __name__ == "__main__":
    build()
