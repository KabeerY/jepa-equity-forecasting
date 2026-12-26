"""Actual-gradient profile and construct tests before student execution."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np

from information_expansion.common import RUN as SOURCE
from response_function_v2.train import load_data
from response_function_v3.seal import verify as verify_previous

from .common import CONFIG, PROJECT, PROPOSAL, RUN, save, setup, sha, utc
from .data import Dataset
from .model import initialize, update


def main():
    setup()
    assert not (RUN / "fit_contract.json").exists()
    np.save(RUN / "teacher/queries.npy", load_data("financial_reference")["queries"])
    tests = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "code/research/tests/test_response_student.py",
        ],
        cwd=PROJECT,
        capture_output=True,
        text=True,
    )
    (RUN / "construct_tests.log").write_text(tests.stdout + tests.stderr)
    assert tests.returncode == 0, tests.stdout + tests.stderr
    data = Dataset("fit")
    with np.load(RUN / "schedules/151151.npz") as z:
        schedule = {k: z[k] for k in z.files}
    model, opt = initialize(151159, np.load(RUN / "teacher/queries.npy"))
    weight, times = 0.0, []
    for step in range(120):
        rows = schedule["rows"][step]
        rows = rows[rows >= 0]
        batch = data.batch(rows, "J", np.full(len(rows), schedule["weights"][step]))
        started = time.monotonic()
        weight, _ = update(model, opt, batch, "J", weight, step)
        if step >= 20:
            times.append(time.monotonic() - started)
    from .fit import selection_score

    started = time.monotonic()
    score = selection_score(model, Dataset("select"))
    seconds = time.monotonic() - started
    old = verify_previous()
    assert old["status"] == "passed"
    sources = [
        *(PROJECT / "code/research/response_student").glob("*.py"),
        CONFIG,
        PROJECT / "code/research/tests/test_response_student.py",
        *PROPOSAL.glob("*.md"),
    ]
    inputs = [
        RUN / "data_manifest.json",
        RUN / "normalization.json",
        RUN / "teacher/selection.json",
        RUN / "teacher/queries.npy",
        RUN / "teacher/checkpoint.pt",
        SOURCE / "final_manifest.json",
    ]
    for folder in (RUN / "data", RUN / "histories", RUN / "schedules"):
        inputs.extend(p for p in folder.rglob("*") if p.is_file())
    from behavior_completion.common import RUN as OLD

    inputs.extend(p for p in (OLD / "fit_history").glob("*.npy"))
    receipt = {
        "status": "passed",
        "at_utc": utc(),
        "construct_tests": 6,
        "construct_optimizer_updates": 59,
        "disposable_profile_updates": 120,
        "profile_warmed_steps": 100,
        "median_actual_student_step_seconds": np.median(times),
        "validation_seconds": seconds,
        "disposable_validation_score": score,
        "estimated_initial_12_parent_two_worker_fit_seconds": 12
        * 3
        * int(schedule["steps_per_pass"])
        * np.median(times)
        / 2,
        "estimate_excludes_io_validation_heads_and_scoring": True,
        "previous_seals": old,
        "candidate_updates_before_contract": 0,
        "no_detector_gate_applied": True,
    }
    save(RUN / "preflight.json", receipt)
    save(
        RUN / "fit_contract.json",
        {
            "at_utc": utc(),
            "sources": {str(p.relative_to(PROJECT)): sha(p) for p in sources},
            "inputs": {str(p.relative_to(PROJECT)): sha(p) for p in inputs},
            "candidate_updates_before_freeze": 0,
            "test_scores_opened": False,
        },
    )
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
