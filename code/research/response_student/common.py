from __future__ import annotations

from pathlib import Path

from behavior_completion.common import read, save, save_torch, utc
from information_expansion.common import PROJECT, sha

RUN = PROJECT / "artifacts/research/response_student_usefulness_2026-11-15_v1"
CONFIG = PROJECT / "config/modeling/response_student_usefulness_2026-11-15_v1.json"
DOCS = PROJECT / "docs/research_examples/2026-11-15/response_student_usefulness"
PROPOSAL = PROJECT / "docs/proposals/2026-11-15-student-usefulness"
TEACHERS = PROJECT / "artifacts/research/response_function_repair_2026-11-15_v3"


def setup():
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    RUN.mkdir(parents=True, exist_ok=True)


def check_contract():
    value = read(RUN / "fit_contract.json")
    for group in ("sources", "inputs"):
        for path, digest in value[group].items():
            assert sha(PROJECT / path) == digest, path
    return sha(RUN / "fit_contract.json")


__all__ = [
    "PROJECT",
    "RUN",
    "CONFIG",
    "DOCS",
    "PROPOSAL",
    "TEACHERS",
    "read",
    "save",
    "save_torch",
    "utc",
    "sha",
    "setup",
    "check_contract",
    "Path",
]
