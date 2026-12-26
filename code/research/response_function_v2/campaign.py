"""Run the four approved qualification coders, then exit without a scoring loop."""

from __future__ import annotations

import os
import subprocess
import sys
import time

from .common import CONFIG, PROJECT, RUN, read, save, setup, sha, utc


def main():
    setup()
    contract = read(RUN / "fit_contract.json")
    for group in ("source_files", "input_files"):
        for path, digest in contract[group].items():
            assert sha(PROJECT / path) == digest, path
    cfg = read(CONFIG)
    jobs = [(basis, seed) for seed in cfg["seeds"] for basis in cfg["basis_sizes"]]
    assert len(jobs) == 4
    running = {}
    completed = []
    started = time.monotonic()
    try:
        while jobs or running:
            if (RUN / "STOP").exists():
                jobs.clear()
            while jobs and len(running) < 2:
                basis, seed = jobs.pop(0)
                name = f"b{basis}_{seed}"
                folder = RUN / "coders" / name
                if (folder / "complete.json").exists():
                    completed.append(name)
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                log = (folder / "train.log").open("a")
                args = [
                    sys.executable,
                    "-B",
                    "-m",
                    "response_function_v2.train",
                    "--seed",
                    str(seed),
                    "--basis",
                    str(basis),
                ]
                if (folder / "resume.pt").exists():
                    args.append("--resume")
                child = subprocess.Popen(
                    args,
                    cwd=PROJECT,
                    env={
                        **os.environ,
                        "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                        "VECLIB_MAXIMUM_THREADS": "1",
                        "PYTHONDONTWRITEBYTECODE": "1",
                    },
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                running[name] = (child, log)
            for name, (child, log) in list(running.items()):
                status = child.poll()
                if status is None:
                    continue
                log.close()
                assert status == 0, (name, status)
                if (RUN / "coders" / name / "complete.json").exists():
                    completed.append(name)
                del running[name]
            save(
                RUN / "campaign_status.json",
                {
                    "at_utc": utc(),
                    "phase": "running"
                    if running
                    else ("stopped" if (RUN / "STOP").exists() else "complete"),
                    "completed": completed,
                    "running": {n: p.pid for n, (p, _) in running.items()},
                    "elapsed_seconds": time.monotonic() - started,
                    "historical_forecast_campaign_spawned": False,
                    "automatic_scoring_loop": False,
                },
            )
            time.sleep(0.5)
    finally:
        for child, log in running.values():
            child.terminate()
            child.wait(timeout=20)
            log.close()
    print(
        {
            "completed_coders": len(completed),
            "seconds": time.monotonic() - started,
            "historical_student_updates": 0,
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
