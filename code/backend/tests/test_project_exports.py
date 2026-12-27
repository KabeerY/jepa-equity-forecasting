import json
import os
import subprocess
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from worldline_api.exports import ExportRequest, export_router, save_project_export
from worldline_api.settings import Settings


def settings_for(root):
    return Settings(project_root=root, data_dir=root / "data", artifact_dir=root / "artifacts")


def test_project_export_preserves_payload_and_never_overwrites(tmp_path):
    payload = {"receipt_id": "example", "model_id": "saved-model", "as_of": "2026-11-30", "forecasts": []}
    request = ExportRequest(kind="forecasts", payload=payload)
    first = save_project_export(settings_for(tmp_path), request)
    second = save_project_export(settings_for(tmp_path), request)
    assert first["relative_path"].startswith("exports/forecasts/")
    assert first["relative_path"] != second["relative_path"]
    assert json.loads((tmp_path / first["relative_path"]).read_text()) == payload
    assert first["sha256"] == second["sha256"]


def test_export_label_cannot_escape_or_follow_redirected_directory(tmp_path):
    request = ExportRequest(kind="market", payload={"as_of": "../../../outside", "stocks": []})
    result = save_project_export(settings_for(tmp_path), request)
    assert (tmp_path / result["relative_path"]).resolve().is_relative_to(tmp_path / "exports")
    outside = tmp_path / "outside"
    outside.mkdir()
    link = tmp_path / "exports" / "inputs"
    if os.name == "nt":
        # Junctions exercise directory redirection without symlink privileges.
        subprocess.run(
            [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", "mklink", "/J", str(link), str(outside)],
            check=True, capture_output=True,
        )
    else:
        link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        save_project_export(settings_for(tmp_path), ExportRequest(kind="inputs", payload={"receipt_id": "x", "ticker": "AAPL", "model_input_tensors": {}}))
    assert list(outside.iterdir()) == []


def test_bad_export_requests_are_explicit(tmp_path):
    app = FastAPI()
    app.include_router(export_router(settings_for(tmp_path)))
    with TestClient(app) as client:
        assert client.post("/api/v1/exports", json={"kind": "../bad", "payload": {}}).status_code == 422
        assert client.post("/api/v1/exports", json={"kind": "market", "payload": {}}).status_code == 422
        assert client.post("/api/v1/exports", json={"kind": "market", "payload": {"stocks": [], "as_of": "2026-11-30"}, "filename": "../bad"}).status_code == 422
    with pytest.raises(ValueError, match="finite"):
        save_project_export(settings_for(tmp_path), ExportRequest(kind="market", payload={"stocks": [], "as_of": "x", "invalid": float("nan")}))


def test_source_only_checkout_starts_without_trained_assets(tmp_path, monkeypatch):
    import worldline_api.forecasts as forecasts
    from worldline_api.app import create_app
    monkeypatch.setattr(forecasts, "RELEASE", tmp_path / "not-installed")
    with TestClient(create_app(settings_for(tmp_path))) as client:
        assert client.get("/api/v1/health").status_code == 200
        response = client.get("/api/v1/forecasts/models")
        assert response.status_code == 503
        assert "not installed" in response.json()["detail"]
