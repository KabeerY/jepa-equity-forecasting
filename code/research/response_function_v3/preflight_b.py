"""Only run adaptation after the frozen estimator leaves a residual failure."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np

from response_function_v2.model import tensor_batch
from response_function_v2.train import load_data

from .common import CONFIG, PROJECT, RUN, PROPOSAL, read, save, setup, sha, utc
from .training import initialize, update, validate


def main():
    setup()
    assert read(RUN / "stage_a/complete.json")["adaptation_stage_needed"]
    directory = RUN / "stage_b"
    directory.mkdir(exist_ok=True)
    assert not (directory / "contract.json").exists()
    tests = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "code/research/tests/test_response_function_adaptation.py",
        ],
        cwd=PROJECT,
        capture_output=True,
        text=True,
    )
    (directory / "tests.log").write_text(tests.stdout + tests.stderr)
    assert tests.returncode == 0, tests.stdout + tests.stderr
    model, ema, opt, rng, _ = initialize(151151)
    financial = load_data("financial_train_60")
    refs = {
        p: tensor_batch(load_data(p + "_reference")) for p in ("financial", "synthetic")
    }
    times = []
    for step in range(120):
        start = time.monotonic()
        update(model, ema, opt, rng, "REHEARSAL", financial, refs)
        if step >= 20:
            times.append(time.monotonic() - start)
    start = time.monotonic()
    value = validate(ema)
    validation_seconds = time.monotonic() - start
    from .common import atomic_torch
    import torch

    start = time.monotonic()
    temporary = directory / "profile_checkpoint.pt"
    atomic_torch(
        temporary, {"model": model.state_dict(), "optimizer": opt.state_dict()}
    )
    torch.load(temporary, weights_only=False)
    checkpoint_seconds = time.monotonic() - start
    temporary.unlink()
    source = [
        PROJECT / "code/research/response_function_v3" / name
        for name in (
            "training.py",
            "geometry.py",
            "estimator.py",
            "draws.py",
            "common.py",
            "preflight_b.py",
            "campaign_b.py",
        )
    ]
    source.extend(
        [
            CONFIG,
            PROPOSAL / "PROTOCOL.md",
            PROJECT / "code/research/tests/test_response_function_adaptation.py",
        ]
    )
    save(
        directory / "preflight.json",
        {
            "status": "passed",
            "tests": 4,
            "unit_optimizer_updates": 17,
            "disposable_profile_updates": 120,
            "median_rehearsal_step_seconds": np.median(times),
            "complete_validation_seconds": validation_seconds,
            "checkpoint_write_read_seconds": checkpoint_seconds,
            "finite_profile_validation": value,
            "estimated_four_parent_4000_update_seconds": 4
            * 4000
            * np.median(times)
            / 2,
            "estimate_excludes_validation_io_and_extra_control": True,
            "backend": "float64 CPU",
            "runtime_is_not_scientific_kill_gate": True,
        },
    )
    save(
        directory / "contract.json",
        {
            "at_utc": utc(),
            "sources": {str(p.relative_to(PROJECT)): sha(p) for p in source},
            "test_labels_opened": False,
            "init": "v2 synthetic-selected checkpoint per paired seed; no financial initialization",
            "algorithm": "reference SVD whitening + augmented QR; fixed training lambda1; unchanged anchors",
            "maximum_teacher_parents": 6,
            "maximum_updates_per_parent": 4000,
            "historical_student_updates": 0,
        },
    )
    print(read(directory / "preflight.json"), flush=True)


if __name__ == "__main__":
    main()
