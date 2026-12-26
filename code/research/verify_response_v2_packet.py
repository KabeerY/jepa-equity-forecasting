"""Independently reconcile saved fixture receipts/labels without importing model code."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify(output: Path) -> dict:
    traces = json.loads((output / "traced_cases.json").read_text())
    issued = [row for row in traces if row["status"] == "issued"]
    errors = []
    for row in issued:
        case = row["case"]
        receipt_id = row["receipt_id"]
        receipt = json.loads(
            (output / "receipts/issued" / (receipt_id + ".json")).read_text()
        )
        payload = {
            k: v
            for k, v in receipt.items()
            if k not in ("receipt_id", "equivalent_value")
        }
        actual_hash = hashlib.sha256(
            json.dumps(
                payload, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
        require(actual_hash == receipt_id, "Receipt content changed")
        require(receipt["case"] == case, "Trace/receipt case differs")
        require(
            datetime.fromisoformat(row["latest_input_available_at"])
            <= datetime.fromisoformat(case["issue_at"]),
            "A future input entered the issued forecast",
        )
        reference = row["outcome_start_observation_not_issue_input"]
        require(
            reference["session"] == case["target_start"], "Wrong outcome reference date"
        )
        if case["lead"] == 1:
            require(
                case["reference_price"] is None,
                "Future reference leaked into initial case",
            )
            require(
                receipt["equivalent_value"] is None,
                "Future dollar value leaked into receipt",
            )
            require(
                datetime.fromisoformat(reference["available_at"])
                > datetime.fromisoformat(case["issue_at"]),
                "Lead-one acceptance fixture does not exercise an unknown start price",
            )
        else:
            require(
                reference["value"] == case["reference_price"], "Wrong revised reference"
            )

        # Decimal arithmetic reconciles explicit source consideration, independently of
        # the production NumPy capital_path implementation or its serialized labels.
        shares, value = Decimal(1), None
        for step in row["target_source_steps"]:
            if value is not None:
                continue  # A terminated position carries cash thereafter.
            shares *= Decimal(str(step["split_ratio"]))
            if step["terminal_cash"] is not None:
                value = shares * (
                    Decimal(str(step["terminal_cash"]))
                    + Decimal(str(step["successor_ratio"]))
                    * Decimal(str(step["successor_close"] or 0))
                )
        if value is None:
            value = shares * Decimal(str(row["target_source_steps"][-1]["close"]))
        realized = float(value / Decimal(str(reference["value"])) - 1)
        outcome = json.loads(
            (output / "receipts/matured" / (receipt_id + ".json")).read_text()
        )
        error = abs(realized - outcome["realized_return"])
        errors.append(error)
        require(error < 1e-12, "Independent label reconciliation failed")
        require(
            abs(realized - row["realized_return"]) < 1e-12,
            "Trace label differs from source consideration",
        )
        require(
            outcome["receipt_id"] == receipt_id, "Outcome belongs to another receipt"
        )

        known_terminal_values = {
            "cash_exit": 120,
            "stock_cash_exit": 70,
            "absorbing_zero": 0,
        }
        if row["trace_id"] in known_terminal_values:
            require(
                value == known_terminal_values[row["trace_id"]],
                "Wrong fixture consideration",
            )
        if row["trace_id"] == "cash_dividend_excluded":
            require(
                value == 99 and realized == -0.01,
                "Ordinary dividend entered capital return",
            )

    by_name = {row["trace_id"]: row for row in issued}
    require(
        by_name["friday_initial"]["case"]["target_id"]
        == by_name["monday_revision"]["case"]["target_id"],
        "Initial/revised targets differ",
    )
    require(
        len(issued) == 11 and len(traces) == 13,
        "Expected clock acceptance cases missing",
    )
    result = {
        "scope": "Independent standard-library receipt/Decimal label audit; synthetic only",
        "production_model_package_imported": False,
        "verified_issued_receipts": len(issued),
        "expected_abstentions": len(traces) - len(issued),
        "maximum_label_absolute_discrepancy": max(errors),
        "passed": True,
    }
    (output / "independent_receipt_audit.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[2]
    print(
        json.dumps(
            verify(project / "artifacts/research/response_v2/e0_2026-11-11"), indent=2
        )
    )
