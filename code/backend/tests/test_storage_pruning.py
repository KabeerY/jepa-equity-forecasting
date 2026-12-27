"""Destructive maintenance contracts use temporary, synthetic cache trees only."""
import importlib.util
import json
from pathlib import Path

import pytest

source = Path(__file__).resolve().parents[3] / "tools/prune_derived_caches.py"
spec = importlib.util.spec_from_file_location("cache_maintenance", source)
maintenance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(maintenance)


def fixture_cache(root):
    path = root / maintenance.FINAL / "features/R/fit_raw.npy"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"fixture derived matrix")
    receipt = path.with_suffix(".json")
    receipt.write_text(json.dumps({"sha256": maintenance.digest(path), "data_manifest_sha256": "fixture", "information": "known issue inputs only; fixed summaries, not full raw histories"}))
    return path, receipt


def test_pruning_records_receipt_and_preserves_model_and_source(tmp_path):
    path, receipt = fixture_cache(tmp_path)
    model = tmp_path / maintenance.FINAL / "parents/important.pt"
    model.parent.mkdir()
    model.write_bytes(b"important model")
    source = tmp_path / maintenance.FINAL / "source.npy"
    source.write_bytes(b"original observations")
    value = maintenance.plan(tmp_path)
    assert path.exists() and receipt.exists()  # planning does not delete
    journal = tmp_path / "evidence/evicted.json"
    maintenance.apply(tmp_path, value, journal)
    recorded = json.loads(journal.read_text())["entries"][0]
    assert recorded["status"] == "evicted" and recorded["original_receipt"]["sha256"]
    assert not path.exists() and not receipt.exists()
    assert model.read_bytes() == b"important model" and source.read_bytes() == b"original observations"


def test_hash_mismatch_and_redirected_target_cannot_be_evicted(tmp_path):
    path, receipt = fixture_cache(tmp_path)
    value = maintenance.plan(tmp_path)
    path.write_bytes(b"changed content")
    with pytest.raises(ValueError, match="does not match"):
        maintenance.apply(tmp_path, value, tmp_path / "bad_hash.json")
    assert path.exists() and receipt.exists()
    value["entries"][0]["path"] = "artifacts/research/important.npy"
    with pytest.raises(ValueError, match="allowlist"):
        maintenance.apply(tmp_path, value, tmp_path / "bad_path.json")
