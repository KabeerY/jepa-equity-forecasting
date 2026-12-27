"""Immutable, serializable evidence and forecast types with explicit clocks."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Literal

Evidence = Literal["synthetic_fixture", "retrospective", "prospective"]


def timestamp(value: str | datetime) -> datetime:
    result = datetime.fromisoformat(value) if isinstance(value, str) else value
    if result.tzinfo is None:
        raise ValueError("An explicit timezone is required")
    return result.astimezone(timezone.utc)


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@dataclass(frozen=True)
class Observation:
    security_id: str
    field: str
    session: str
    value: float | None
    observed_at: str
    available_at: str
    source_hash: str
    vintage: str
    missing_reason: str | None = None
    evidence: Evidence = "synthetic_fixture"
    price_basis: str = "as_traded_unadjusted"

    def __post_init__(self) -> None:
        if self.evidence not in ("synthetic_fixture", "retrospective", "prospective"):
            raise ValueError("Unknown evidence kind")
        if timestamp(self.available_at) < timestamp(self.observed_at):
            raise ValueError("An observation cannot be available before it occurred")
        if self.value is None and not self.missing_reason:
            raise ValueError("Missing observations require a reason")
        if self.value is not None and not math.isfinite(self.value):
            raise ValueError("Nonfinite observations are not admitted")
        if not self.source_hash or not self.vintage:
            raise ValueError("Source hash and vintage are required")


@dataclass(frozen=True)
class ForecastCase:
    security_id: str
    issue_session: str
    issue_at: str
    target_start: str
    target_end: str
    maturity_at: str
    horizon: int
    lead: int
    target_id: str
    snapshot_hash: str
    reference_price: float | None
    price_basis: str = "split_neutral_capital_per_original_share"
    evidence: Evidence = "synthetic_fixture"

    def __post_init__(self) -> None:
        if self.evidence not in ("synthetic_fixture", "retrospective", "prospective"):
            raise ValueError("Unknown evidence kind")
        if self.horizon not in (1, 5, 20) or self.lead not in (0, 1):
            raise ValueError("Unsupported daily horizon or comparison lead")
        if timestamp(self.maturity_at) <= timestamp(self.issue_at):
            raise ValueError("An issued forecast must precede maturity")
        if self.lead == 1 and self.reference_price is not None:
            raise ValueError("The future target-start price is unknown at lead one")
        if self.reference_price is not None and self.reference_price <= 0:
            raise ValueError("Reference price must be positive")


@dataclass(frozen=True)
class ForecastReceipt:
    case: ForecastCase
    model_id: str
    model_hash: str
    scenario_seed: int
    n_scenarios: int
    median_return: float
    lower_return: float
    upper_return: float
    positive_probability: float
    calibration: str = "raw_uncalibrated_fixture"

    def __post_init__(self) -> None:
        values = (self.median_return, self.lower_return, self.upper_return)
        if not all(math.isfinite(x) and x >= -1 for x in values):
            raise ValueError("Invalid capital-return quantiles")
        if not self.lower_return <= self.median_return <= self.upper_return:
            raise ValueError("Crossed quantiles")
        if not 0 <= self.positive_probability <= 1 or self.n_scenarios < 2:
            raise ValueError("Invalid scenario summary")

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["receipt_id"] = digest(payload)
        price = self.case.reference_price
        payload["equivalent_value"] = (
            None
            if price is None
            else {
                "reference": price,
                "median": price * (1 + self.median_return),
                "lower": price * (1 + self.lower_return),
                "upper": price * (1 + self.upper_return),
                "basis": self.case.price_basis,
            }
        )
        return payload
