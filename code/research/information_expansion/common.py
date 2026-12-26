from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[3]
RUN = PROJECT / "artifacts/research/information_expansion_2026-11-14_v1"
CONFIG = PROJECT / "config/modeling/information_expansion_2026-11-14.json"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clean(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    return None if isinstance(value, float) and not np.isfinite(value) else value


def save(name, value):
    path = RUN / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(clean(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def load(name):
    return json.loads((RUN / name).read_text())


def issuer_split(cik, protected):
    if cik in protected:
        return "protected_original_cohort"
    n = (
        int(
            hashlib.sha256(("information-expansion-v1:" + cik).encode()).hexdigest(), 16
        )
        % 5
    )
    return "issuer_validation" if n == 0 else "issuer_holdout" if n == 1 else "fit"
