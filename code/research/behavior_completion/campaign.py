"""At most thirty bounded local parents; no automatic retries or scoring loop."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

from .common import CONFIG, PROJECT, RUN, read, save, setup, utc

STOP_REQUESTED = False


def request_stop(*_):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def main():
    setup()
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    cfg = read(CONFIG)
    assert (
        cfg["execution_authorized"]
        and read(RUN / "preflight.json")["status"] == "passed"
    )
    assert (RUN / "fit_contract.json").exists()
    jobs = [(cell, seed) for seed in cfg["seeds"] for cell in cfg["cells"]]
    assert len(jobs) == 30 and cfg["max_parallel_cpu_workers"] == 2
    if (RUN / "STOP").exists():
        raise RuntimeError(
            "Explicit stop marker exists; resume only after review"
        )
    (RUN / "parents").mkdir(exist_ok=True)
    pending = [
        (cell, seed)
        for cell, seed in jobs
        if not (RUN / "parents" / f"{cell}_{seed}" / "complete.json").exists()
    ]
    running = {}
    started = time.monotonic()
    previous = (
        read(RUN / "campaign_status.json")
        if (RUN / "campaign_status.json").exists()
        else {}
    )
    consumed = previous.get("coordinator_active_seconds", 0.0)
    error = None
    try:
        while pending or running:
            elapsed = consumed + time.monotonic() - started
            if (
                STOP_REQUESTED
                or (RUN / "STOP").exists()
                or elapsed > cfg["overall_active_budget_seconds"]
            ):
                error = "clean stop request or fixed overall budget"
                break
            while pending and len(running) < 2:
                cell, seed = pending.pop(0)
                path = RUN / "parents" / f"{cell}_{seed}"
                path.mkdir(exist_ok=True)
                log = (path / "run.log").open("a")
                env = os.environ.copy()
                env.update(
                    {
                        "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                        "VECLIB_MAXIMUM_THREADS": "1",
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "PYTHONPATH": "code/research:code/modeling",
                    }
                )
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "behavior_completion.train",
                        "--cell",
                        cell,
                        "--seed",
                        str(seed),
                    ],
                    cwd=PROJECT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                running[process.pid] = (process, log, path.name)
                print({"started": path.name, "pid": process.pid}, flush=True)
            for pid, (process, log, name) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del running[pid]
                print({"finished": name, "exit_code": code}, flush=True)
                if code != 0:
                    error = (
                        f"Parent {name} stopped with exit {code}; no automatic retry"
                    )
                    break
            complete = sum(
                (RUN / "parents" / f"{c}_{s}" / "complete.json").exists()
                for c, s in jobs
            )
            save(
                RUN / "campaign_status.json",
                {
                    "phase": "fitting" if error is None else "stopping",
                    "complete_parents": complete,
                    "planned_parents": 30,
                    "running": {str(k): v[2] for k, v in running.items()},
                    "pending": len(pending),
                    "coordinator_active_seconds": elapsed,
                    "at_utc": utc(),
                    "error": error,
                },
            )
            if error:
                break
            time.sleep(2)
    finally:
        for process, _, _ in running.values():
            if process.poll() is None:
                process.terminate()
        deadline = time.monotonic() + 55
        while (
            any(p.poll() is None for p, _, _ in running.values())
            and time.monotonic() < deadline
        ):
            time.sleep(0.2)
        for process, log, _ in running.values():
            if process.poll() is None:
                process.kill()
            process.wait()
            log.close()
        complete = sum(
            (RUN / "parents" / f"{c}_{s}" / "complete.json").exists() for c, s in jobs
        )
        save(
            RUN / "campaign_status.json",
            {
                "phase": "trained" if complete == 30 and error is None else "stopped",
                "complete_parents": complete,
                "planned_parents": 30,
                "running": {},
                "coordinator_active_seconds": consumed + time.monotonic() - started,
                "at_utc": utc(),
                "error": error,
                "scoring_loop_spawned": False,
            },
        )
    return 0 if complete == 30 and error is None else 75


if __name__ == "__main__":
    raise SystemExit(main())
