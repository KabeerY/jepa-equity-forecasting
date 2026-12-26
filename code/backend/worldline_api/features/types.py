from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    name: str
    family: str
    source_group: str
    units: str
    formula: str
    availability: str
    binary: bool = False
    fit_population: Literal["all_observed", "event_rows"] = "all_observed"

    def to_dict(self) -> dict[str, str | bool]:
        return asdict(self)
