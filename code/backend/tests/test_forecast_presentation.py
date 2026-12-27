"""Read-only demo and clock metadata must not run the forecasting pipeline."""
import hashlib
import json
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import worldline_api.forecasts as forecasts


@pytest.fixture
def presentation_api(tmp_path, monkeypatch):
    monkeypatch.setattr(forecasts, "RUNTIME", tmp_path)

    def forbidden():
        raise AssertionError("Presentation endpoints must not initialize models or refresh inputs")

    monkeypatch.setattr(forecasts, "ForecastDemo", forbidden)
    app = FastAPI()
    app.include_router(forecasts.forecast_router())
    with TestClient(app) as client:
        yield client, tmp_path


def test_saved_demo_returns_the_exact_pinned_receipt(presentation_api):
    client, root = presentation_api
    receipt_id = str(uuid4())
    payload = {"receipt_id": receipt_id, "issued_at": "2026-12-02T17:47:51+00:00",
               "as_of": "2026-11-30", "model_alias": "hybrid",
               "forecasts": [{"ticker": "AAPL", "status": "forecast_available",
                              "marginal_forecasts": [{"raw_distribution": {"weights": [0.4, 0.6],
                                                                         "location": [0.01, -0.01],
                                                                         "scale": [0.03, 0.05]}}]}]}
    path = root / "receipts" / (receipt_id + ".json")
    path.parent.mkdir()
    path.write_text(json.dumps(payload))
    original = path.read_bytes()
    (root / "demo_receipt.json").write_text(json.dumps({
        "receipt_id": receipt_id, "ticker": "AAPL", "sha256": hashlib.sha256(original).hexdigest(),
    }))
    response = client.get("/api/v1/forecasts/demo-receipt")
    assert response.status_code == 200
    assert response.json() == payload
    assert path.read_bytes() == original
    assert not (root / "latest_receipt.json").exists()
    path.write_text(json.dumps({**payload, "as_of": "2026-12-03"}))
    assert client.get("/api/v1/forecasts/demo-receipt").status_code == 409


def test_missing_or_invalid_demo_is_explicit(presentation_api):
    client, root = presentation_api
    assert client.get("/api/v1/forecasts/demo-receipt").status_code == 404
    for reference in ({}, {"receipt_id": "../../outside"}, {"receipt_id": str(uuid4()), "sha256": "bad"}):
        (root / "demo_receipt.json").write_text(json.dumps(reference))
        assert client.get("/api/v1/forecasts/demo-receipt").status_code == 409


@pytest.mark.parametrize("session,close", [
    ("2026-12-01", "2026-12-01T21:00:00+00:00"),  # Standard time.
    ("2026-08-28", "2026-08-28T20:00:00+00:00"),  # Daylight saving time.
    ("2026-11-27", "2026-11-27T18:00:00+00:00"),  # 13:00 NY early close.
])
def test_horizon_clock_respects_the_exchange_session(presentation_api, session, close):
    client, _ = presentation_api
    response = client.get(f"/api/v1/forecasts/session-clock/{session}")
    assert response.status_code == 200
    assert response.json() == {"session": session, "close_at": close, "calendar": "XNYS"}


def test_invalid_and_non_session_clocks_do_not_invent_a_close(presentation_api):
    client, _ = presentation_api
    assert client.get("/api/v1/forecasts/session-clock/2026-12-05").status_code == 404
    assert client.get("/api/v1/forecasts/session-clock/2026-02-31").status_code == 422
