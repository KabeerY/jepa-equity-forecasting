"""Offload must never train an assigned parent twice or accept substituted weights."""
import json
from pathlib import Path

import pytest
from worldline_cloud import controller
from worldline_final import fit


def test_assigned_parent_waits_instead_of_fitting_locally(tmp_path, monkeypatch):
    item = {"view": "R", "objective": "SUP", "seed": 123,
            "spec": {"backbone": "gru"}}
    name = fit.parent_id(item)
    (tmp_path / "cloud_assignments.json").write_text(json.dumps({"parents": {name: {}}}))
    monkeypatch.setattr(controller, "RUN", tmp_path)
    monkeypatch.setattr(fit, "STOP_REQUESTED", True)
    def duplicate(*args, **kwargs):
        raise AssertionError("Assigned cloud parent reached the local optimizer")
    monkeypatch.setattr(controller, "_local_train", duplicate)
    assert controller.owned_train(item, 12, "F3") == {"status": "paused"}


def test_nonassigned_parent_keeps_the_local_training_path(tmp_path, monkeypatch):
    item = {"view": "R", "objective": "SUP", "seed": 123,
            "spec": {"backbone": "attention"}}
    (tmp_path / "cloud_assignments.json").write_text(json.dumps({"parents": {}}))
    monkeypatch.setattr(controller, "RUN", tmp_path)
    calls = []
    def local(*args, **kwargs):
        calls.append((args, kwargs))
        return {"status": "local"}
    monkeypatch.setattr(controller, "_local_train", local)
    assert controller.owned_train(item, 12, "F2", device="mps") == {"status": "local"}
    assert len(calls) == 1 and calls[0][1]["device"] == "mps"


def test_substituted_cloud_identity_is_rejected_before_loading_weights(tmp_path):
    item = {"view": "R", "objective": "SUP", "seed": 123,
            "spec": {"backbone": "gru"}}
    (tmp_path / "cloud_receipt.json").write_text(json.dumps({
        "parent": fit.parent_id(item), "identity": dict(item, seed=999)}))
    with pytest.raises(ValueError, match="different model identity"):
        controller.verify_import(tmp_path, item, 12)
