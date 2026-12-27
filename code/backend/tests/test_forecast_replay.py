import hashlib
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from worldline_api.forecast_replay import replay_router


@pytest.fixture
def replay(tmp_path):
    case = {
        "evidence": "synthetic_fixture",
        "lead": 1,
        "reference_price": None,
        "price_basis": "split_neutral_capital_per_original_share",
        "maturity_at": "2024-03-12T22:00:00+00:00",
    }
    payload = {"case": case, "median_return": 0.01, "lower_return": -0.02, "upper_return": 0.03}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    receipt_id = hashlib.sha256(encoded.encode()).hexdigest()
    payload.update(receipt_id=receipt_id, equivalent_value=None)
    issued = tmp_path / "receipts/issued"
    issued.mkdir(parents=True)
    (issued / (receipt_id + ".json")).write_text(json.dumps(payload))
    matured = tmp_path / "receipts/matured"
    matured.mkdir()
    outcome = {
        "receipt_id": receipt_id,
        "evidence": "synthetic_fixture",
        "available_at": case["maturity_at"],
        "realized_return": 0.02,
    }
    (matured / (receipt_id + ".json")).write_text(json.dumps(outcome))
    app = FastAPI()
    app.include_router(replay_router(tmp_path))
    return TestClient(app), tmp_path, receipt_id


def test_replay_requires_fixture_opt_in_and_repeats(replay):
    client, _, receipt_id = replay
    url = f"/api/v1/forecast-replay/receipts/{receipt_id}"
    assert client.get(url).status_code == 422
    first = client.get(url + "?allow_fixture=true")
    assert first.status_code == 200
    assert first.json() == client.get(url + "?allow_fixture=true").json()
    assert first.json()["equivalent_value"] is None
    assert client.post(url).status_code == 405


def test_forecast_endpoint_cannot_read_outcomes(replay, monkeypatch):
    client, _, receipt_id = replay
    original = Path.read_text

    def guarded(path, *args, **kwargs):
        if "matured" in path.parts:
            raise AssertionError("Forecast handler touched outcome storage")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded)
    assert (
        client.get(f"/api/v1/forecast-replay/receipts/{receipt_id}?allow_fixture=true").status_code
        == 200
    )


def test_outcome_checks_availability_and_tamper(replay):
    client, root, receipt_id = replay
    url = f"/api/v1/forecast-replay/receipts/{receipt_id}/outcome?allow_fixture=true"
    assert client.get(url).json()["realized_return"] == 0.02
    path = root / "receipts/matured" / (receipt_id + ".json")
    outcome = json.loads(path.read_text())
    outcome["available_at"] = "2099-01-01T00:00:00Z"
    path.write_text(json.dumps(outcome))
    assert client.get(url).status_code == 422
    issued = root / "receipts/issued" / (receipt_id + ".json")
    payload = json.loads(issued.read_text())
    payload["median_return"] = 0.8
    issued.write_text(json.dumps(payload))
    assert client.get(url.replace("/outcome", "")).status_code == 422


def test_empty_catalog_is_explicit(replay):
    client, _, _ = replay
    data = client.get("/api/v1/forecast-replay/catalog").json()
    assert data["status"] == "not_generated" and data["receipts"] == []
