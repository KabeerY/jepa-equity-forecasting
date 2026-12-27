"""Content-addressed immutable receipts; outcomes live in a distinct namespace."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .schema import ForecastCase, ForecastReceipt, canonical, timestamp


class ReceiptStore:
    def __init__(self, root: Path):
        self.root = root
        (root / "issued").mkdir(parents=True, exist_ok=True)
        (root / "matured").mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _immutable(path: Path, payload: dict) -> None:
        content = canonical(payload) + "\n"
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_text() != content:
                raise ValueError("Attempt to rewrite immutable evidence") from None
        finally:
            temporary.unlink(missing_ok=True)

    def issue(self, receipt: ForecastReceipt) -> dict:
        payload = receipt.to_dict()
        self._immutable(self.root / "issued" / (payload["receipt_id"] + ".json"), payload)
        return payload

    def get(self, receipt_id: str) -> dict:
        if len(receipt_id) != 64 or any(c not in "0123456789abcdef" for c in receipt_id):
            raise ValueError("Invalid receipt ID")
        payload = json.loads((self.root / "issued" / (receipt_id + ".json")).read_text())
        fields = {
            k: v for k, v in payload.items() if k not in ("receipt_id", "equivalent_value", "case")
        }
        validated = ForecastReceipt(case=ForecastCase(**payload["case"]), **fields).to_dict()
        if validated != payload or validated["receipt_id"] != receipt_id:
            raise ValueError("Receipt content hash mismatch")
        return payload

    def mature(
        self,
        receipt_id: str,
        *,
        now: str,
        value: float,
        source_hash: str,
        outcome_available_at: str,
    ) -> dict:
        receipt = self.get(receipt_id)
        if timestamp(now) < max(
            timestamp(receipt["case"]["maturity_at"]), timestamp(outcome_available_at)
        ):
            raise ValueError("outcome_not_matured_or_available")
        payload = {
            "receipt_id": receipt_id,
            "realized_return": value,
            "source_hash": source_hash,
            "available_at": outcome_available_at,
            "evidence": receipt["case"]["evidence"],
        }
        canonical(payload)  # Reject nonfinite values before persistence.
        if value < -1 or not source_hash:
            raise ValueError("Invalid matured outcome")
        self._immutable(self.root / "matured" / (receipt_id + ".json"), payload)
        return payload
