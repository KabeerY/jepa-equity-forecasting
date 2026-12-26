from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[3]
BUILD = PROJECT / "artifacts/research/worldline_final_build_2026-11-17_v1"
PHASE1 = PROJECT / "artifacts/research/worldline_final_2026-11-16_v1"
SOURCE = PROJECT / "artifacts/research/worldline_final_source_2026-11-16_v1"
CONFIG = PROJECT / "config/modeling/worldline_final_build_2026-11-17_v1.json"
M6 = PROJECT / "artifacts/research/worldline_final_m6_v2_2026-11-17_v1"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save(path, value):
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(clean(value), indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def configure_fold(folder):
    """Configure frozen helpers before importing their path-bound modules.

    Each refit uses its own process. This never changes their source files or
    shares a mutable run context between simultaneous folds.
    """
    import sys
    prohibited = ("worldline_final.data", "worldline_final.training", "worldline_final.classical")
    if any(name in sys.modules for name in prohibited):
        raise RuntimeError("Start a fresh process for each fold context")
    from worldline_final import common
    common.RUN = Path(folder).resolve()
    common.CONFIG = common.RUN / "configuration.json"
    plan_path = common.RUN / "plan.json"
    plan = read(plan_path) if plan_path.exists() else {}
    common.SOURCE = BUILD / "refreshed_source" if plan.get("source_version")=="refreshed_source" else SOURCE
    if plan.get("source_version")=="refreshed_source":
        assert (common.SOURCE / "QUALIFIED.json").exists()
    return common
