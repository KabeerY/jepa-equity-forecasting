"""Measure actual solver/gradient work before any qualifying coder trajectories."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import torch

from .common import CONFIG, PROJECT, RUN, read, save, setup, sha, utc
from .model import FunctionCoder, tensor_batch
from .train import load_data, sample_batch


def profile(device):
    torch.manual_seed(151150)
    try:
        model = FunctionCoder(16).to(device)
    except (RuntimeError, TypeError, NotImplementedError) as error:
        return {
            "status": "unsupported_required_precision",
            "updates": 0,
            "reason": str(error)[:700],
        }
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    batch = sample_batch(load_data("financial_train_60"), np.random.default_rng(12), 16)
    batch = {k: v.to(device) for k, v in batch.items()}
    reference = {
        k: v.to(device)
        for k, v in tensor_batch(load_data("financial_reference")).items()
    }
    times = []
    updates = 0
    try:
        for step in range(120):
            if device == "mps":
                torch.mps.synchronize()
            start = time.monotonic()
            opt.zero_grad(set_to_none=True)
            loss, _ = model.loss(batch, reference, reference["queries"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
            opt.step()
            updates += 1
            if device == "mps":
                torch.mps.synchronize()
            if step >= 20:
                times.append(time.monotonic() - start)
        return {
            "status": "passed",
            "updates": updates,
            "timed_steps": len(times),
            "median_step_seconds": float(np.median(times)),
            "loss": float(loss.detach().cpu()),
        }
    except (RuntimeError, NotImplementedError) as error:
        return {
            "status": "unsupported_or_failed",
            "updates": updates,
            "reason": str(error)[:700],
        }


def main():
    setup()
    assert not (RUN / "fit_contract.json").exists()
    tests = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "code/research/tests/test_response_function_qualification_v2.py",
        ],
        cwd=PROJECT,
        capture_output=True,
        text=True,
    )
    (RUN / "qualification_tests.log").write_text(tests.stdout + tests.stderr)
    assert tests.returncode == 0, tests.stdout + tests.stderr
    cpu = profile("cpu")
    assert cpu["status"] == "passed"
    mps = (
        profile("mps")
        if torch.backends.mps.is_available()
        else {"status": "unavailable", "updates": 0}
    )
    cfg = read(CONFIG)
    save(
        RUN / "preflight.json",
        {
            "status": "passed",
            "at_utc": utc(),
            "tests": 8,
            "unit_optimizer_updates": 17,
            "cpu": cpu,
            "mps": mps,
            "selected_backend": "cpu",
            "disposable_profile_updates": cpu["updates"] + mps["updates"],
            "estimated_four_coder_training_seconds_from_median": 4
            * (cfg["synthetic_steps"] + cfg["financial_steps"])
            * cpu["median_step_seconds"]
            / 2,
            "estimate_excludes_validation_and_io": True,
            "full_student_campaign_authorized": False,
        },
    )
    source = [
        *[
            __import__("pathlib").Path(__file__).parent / name
            for name in (
                "__init__.py",
                "common.py",
                "model.py",
                "synthetic.py",
                "prepare.py",
                "train.py",
                "preflight.py",
                "campaign.py",
            )
        ],
        PROJECT / "code/research/tests/test_response_function_qualification_v2.py",
        CONFIG,
        PROJECT
        / "docs/proposals/2026-11-15-response-function-qualification/PROTOCOL.md",
    ]
    save(
        RUN / "fit_contract.json",
        {
            "at_utc": utc(),
            "source_files": {
                str(p.relative_to(PROJECT)): sha(p) for p in sorted(source)
            },
            "input_files": {
                str(p.relative_to(PROJECT)): sha(p)
                for p in sorted((RUN / "data").glob("*"))
                if p.is_file()
            },
            "configuration_sha256": sha(CONFIG),
            "neural_teacher_coders": 4,
            "maximum_candidate_coder_updates": 16000,
            "historical_student_updates": 0,
            "initial_runtime_is_not_a_scientific_kill_gate": True,
        },
    )
    print(read(RUN / "preflight.json"), flush=True)


if __name__ == "__main__":
    main()
