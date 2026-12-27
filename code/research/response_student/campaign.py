"""At most two workers; finite paired extensions, clean stop and no scoring chain."""

from __future__ import annotations

import os
import subprocess
import sys
import time

from .common import CONFIG, PROJECT, RUN, read, save, setup, utc


def run_round(jobs, passes):
    pending, active = list(jobs), {}
    try:
        while pending or active:
            if (RUN / "STOP").exists():
                pending.clear()
            while pending and len(active) < 2:
                arm, seed = pending.pop(0)
                name = f"{arm}_{seed}"
                folder = RUN / "parents" / name
                folder.mkdir(parents=True, exist_ok=True)
                if (folder / "status.json").exists() and read(folder / "status.json")[
                    "passes"
                ] >= passes:
                    continue
                log = (folder / "training.log").open("a")
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "response_student.fit",
                        "--arm",
                        arm,
                        "--seed",
                        str(seed),
                        "--passes",
                        str(passes),
                    ],
                    cwd=PROJECT,
                    env=os.environ,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                active[name] = (process, log)
            for name, (process, log) in list(active.items()):
                code = process.poll()
                if code is not None:
                    log.close()
                    assert code == 0 or code == 75 and (RUN / "STOP").exists(), (
                        name,
                        code,
                    )
                    del active[name]
            save(
                RUN / "campaign_status.json",
                {
                    "phase": "running",
                    "pass_budget": passes,
                    "pending": len(pending),
                    "running": {n: p.pid for n, (p, _) in active.items()},
                    "at_utc": utc(),
                },
            )
            time.sleep(1)
    finally:
        for process, log in active.values():
            process.terminate()
            process.wait(timeout=30)
            log.close()


def main():
    setup()
    assert read(RUN / "preflight.json")["status"] == "passed"
    assert not (RUN / "campaign_complete.json").exists()
    cfg = read(CONFIG)
    jobs = [(arm, seed) for seed in cfg["seeds"] for arm in cfg["arms"]]
    started = time.monotonic()
    decisions = []
    final = None
    for passes in range(cfg["initial_passes"], cfg["maximum_passes"] + 1):
        run_round(jobs, passes)
        if (RUN / "STOP").exists():
            return
        evidence = []
        for arm, seed in jobs:
            records = read(RUN / f"parents/{arm}_{seed}/curve.json")["records"]
            last, before = records[-1], records[-2]
            gain = 1 - last["validation"] / before["validation"]
            evidence.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "relative_improvement": gain,
                    "best_at_boundary": last["validation"]
                    == min(r["validation"] for r in records),
                }
            )
        extend = any(
            r["relative_improvement"] >= cfg["extension_relative_improvement"]
            and r["best_at_boundary"]
            for r in evidence
        )
        decisions.append(
            {"passes": passes, "validation_only_extend": extend, "evidence": evidence}
        )
        save(RUN / "extension_decisions.json", decisions)
        final = passes
        if not extend:
            break
    parents = [read(RUN / f"parents/{arm}_{seed}/status.json") for arm, seed in jobs]
    save(
        RUN / "campaign_complete.json",
        {
            "status": "complete",
            "parents": parents,
            "candidate_optimizer_updates": sum(r["optimizer_updates"] for r in parents),
            "passes_per_parent": final,
            "boundary_still_improving": decisions[-1]["validation_only_extend"],
            "coordinator_seconds": time.monotonic() - started,
            "automatic_scoring_or_architecture_chain": False,
            "at_utc": utc(),
        },
    )
    save(
        RUN / "campaign_status.json",
        {
            "phase": "complete",
            "running": {},
            "pending": 0,
            "passes": final,
            "at_utc": utc(),
        },
    )
    print(read(RUN / "campaign_complete.json"), flush=True)


if __name__ == "__main__":
    main()
