from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import torch

from information_expansion.common import PROJECT, clean, sha

RUN = PROJECT / "artifacts/research/behavior_completion_2026-11-14_v1"
CONFIG = PROJECT / "config/modeling/behavior_completion_2026-11-14.json"
DOCS = PROJECT / "docs/research_examples/2026-11-14/behavior_completion"


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w") as stream:
        json.dump(clean(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def save_torch(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    RUN.mkdir(parents=True, exist_ok=True)


def check_fit_contract():
    contract = read(RUN / "fit_contract.json")
    for key, digest in contract["source_files"].items():
        assert sha(PROJECT / key) == digest, key
    for key, digest in contract["input_files"].items():
        assert sha(PROJECT / key) == digest, key
    return sha(RUN / "fit_contract.json")
