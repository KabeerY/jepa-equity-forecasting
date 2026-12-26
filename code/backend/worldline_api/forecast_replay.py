"""Read-only replay of issued receipts. No training or target access on forecast GET."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query


class ForecastReplayRepository:
    def __init__(self, root: Path):
        self.root = root

    def catalog(self) -> dict:
        path = self.root / "replay_catalog.json"
        if not path.exists():
            return {
                "status": "not_generated",
                "receipts": [],
                "scorecards": {},
                "note": "No forecast-replay packet exists yet.",
            }
        return {"status": "available", **json.loads(path.read_text())}

    def receipt(self, receipt_id: str, allow_fixture: bool = False) -> dict:
        if not re.fullmatch(r"[0-9a-f]{64}", receipt_id):
            raise ValueError("Invalid receipt ID")
        path = self.root / "receipts" / "issued" / (receipt_id + ".json")
        payload = json.loads(path.read_text())
        original = {
            key: value
            for key, value in payload.items()
            if key not in ("receipt_id", "equivalent_value")
        }
        encoded = json.dumps(original, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if hashlib.sha256(encoded.encode()).hexdigest() != receipt_id:
            raise ValueError("Receipt hash verification failed")
        case = payload["case"]
        fixture = case["evidence"] == "synthetic_fixture"
        if fixture and not allow_fixture:
            raise ValueError("Explicit fixture replay is required")
        if not fixture:
            report = json.loads((self.root / "report.json").read_text())
            if report.get("e0_financial_gate") != "passed":
                raise ValueError("Financial data gate has not passed")
        reference = case["reference_price"]
        equivalent = (
            None
            if reference is None
            else {
                "reference": reference,
                "median": reference * (1 + payload["median_return"]),
                "lower": reference * (1 + payload["lower_return"]),
                "upper": reference * (1 + payload["upper_return"]),
                "basis": case["price_basis"],
            }
        )
        if payload.get("equivalent_value") != equivalent or (
            case["lead"] == 1 and reference is not None
        ):
            raise ValueError("Invalid target-start price translation")
        return payload

    def outcome(self, receipt_id: str, allow_fixture: bool = False) -> dict:
        receipt = self.receipt(receipt_id, allow_fixture)
        payload = json.loads(
            (self.root / "receipts" / "matured" / (receipt_id + ".json")).read_text()
        )
        if (
            payload["receipt_id"] != receipt_id
            or payload["evidence"] != receipt["case"]["evidence"]
        ):
            raise ValueError("Outcome/receipt provenance differs")
        now = datetime.now(UTC)
        for value in (receipt["case"]["maturity_at"], payload["available_at"]):
            point = datetime.fromisoformat(value)
            if point.tzinfo is None or point > now:
                raise ValueError("Outcome is not yet available")
        if not math.isfinite(payload["realized_return"]) or payload["realized_return"] < -1:
            raise ValueError("Invalid matured capital return")
        return payload


def replay_router(root: Path) -> APIRouter:
    router = APIRouter(prefix="/api/v1/forecast-replay", tags=["forecast-replay"])
    repository = ForecastReplayRepository(root)

    @router.get("/catalog")
    def catalog() -> dict:
        return repository.catalog()

    @router.get("/receipts/{receipt_id}")
    def receipt(receipt_id: str, allow_fixture: bool = Query(default=False)) -> dict:
        try:
            return repository.receipt(receipt_id, allow_fixture)
        except FileNotFoundError as error:
            raise HTTPException(404, "Issued forecast not found") from error
        except (ValueError, KeyError) as error:
            raise HTTPException(422, str(error)) from error

    @router.get("/receipts/{receipt_id}/outcome")
    def outcome(receipt_id: str, allow_fixture: bool = Query(default=False)) -> dict:
        try:
            return repository.outcome(receipt_id, allow_fixture)
        except FileNotFoundError as error:
            raise HTTPException(404, "Matured outcome not found") from error
        except (ValueError, KeyError) as error:
            raise HTTPException(422, str(error)) from error

    return router
