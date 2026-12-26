from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[3]
BASE = PROJECT / "artifacts/research/information_expansion_2026-11-14_v1"
STUDENT = PROJECT / "artifacts/research/response_student_usefulness_2026-11-15_v1"
SOURCE = PROJECT / "artifacts/research/broad_source_repair_2026-11-15_v2"
RUN = PROJECT / "artifacts/research/company_transfer_2026-11-15_v1"
CONFIG = PROJECT / "config/modeling/company_transfer_2026-11-15_v1.json"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, Path):
        return str(x.relative_to(PROJECT)) if x.is_relative_to(PROJECT) else str(x)
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(value), indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)

