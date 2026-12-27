from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ProgressCallback = Callable[[str, int, int, str], None]


@dataclass(slots=True)
class AdapterResult:
    source: str
    status: str
    rows: int = 0
    path: Path | None = None
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["path"] = str(self.path) if self.path else None
        return payload


def noop_progress(_: str, __: int, ___: int, ____: str) -> None:
    return None
