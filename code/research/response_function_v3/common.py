from __future__ import annotations

from pathlib import Path

import torch

from response_function_v2.common import (
    PROJECT,
    atomic_torch,
    clean,
    read,
    save,
    sha,
    utc,
)

BASE = PROJECT / "artifacts/research/response_function_qualification_2026-11-15_v2"
RUN = PROJECT / "artifacts/research/response_function_repair_2026-11-15_v3"
CONFIG = PROJECT / "config/modeling/response_function_repair_2026-11-15_v3.json"
DOCS = PROJECT / "docs/research_examples/2026-11-15/response_function_repair_v3"
PROPOSAL = PROJECT / "docs/proposals/2026-11-15-response-function-repair"


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    RUN.mkdir(parents=True, exist_ok=True)


__all__ = [
    "PROJECT",
    "BASE",
    "RUN",
    "CONFIG",
    "DOCS",
    "PROPOSAL",
    "atomic_torch",
    "clean",
    "read",
    "save",
    "sha",
    "utc",
    "setup",
    "Path",
]
