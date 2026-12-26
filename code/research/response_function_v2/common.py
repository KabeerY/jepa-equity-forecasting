from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[3]
RUN = PROJECT / "artifacts/research/response_function_qualification_2026-11-15_v2"
CONFIG = PROJECT / "config/modeling/response_function_qualification_2026-11-15_v2.json"
DOCS = PROJECT / "docs/research_examples/2026-11-15/response_function_qualification_v2"


def read(path):
    return json.loads(Path(path).read_text())


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(
        json.dumps(clean(obj), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    RUN.mkdir(parents=True, exist_ok=True)


def atomic_torch(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(obj, temp)
    os.replace(temp, path)
