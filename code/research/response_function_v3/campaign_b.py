"""Validation-driven finite teacher adaptation; no student campaign is chained."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np

from .common import CONFIG, PROJECT, RUN, atomic_torch, read, save, setup, sha, utc
from .training import initialize, pack, validate


def round_jobs(jobs, steps):
    queue = list(jobs)
    active = {}
    try:
        while queue or active:
            if (RUN / "STOP").exists():
                queue.clear()
            while queue and len(active) < 2:
                seed, variant = queue.pop(0)
                name = f"{variant}_{seed}"
                folder = RUN / "stage_b" / name
                folder.mkdir(exist_ok=True)
                log = (folder / "train.log").open("a")
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "response_function_v3.training",
                        "--seed",
                        str(seed),
                        "--variant",
                        variant,
                        "--steps",
                        str(steps),
                    ],
                    cwd=PROJECT,
                    env=os.environ,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                active[name] = (process, log)
            for name, (process, log) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                assert code == 0, (name, code)
                del active[name]
            save(
                RUN / "stage_b/status.json",
                {
                    "phase": "running" if active else "round_complete",
                    "round_steps": steps,
                    "at_utc": utc(),
                    "running": {n: p.pid for n, (p, _) in active.items()},
                    "historical_student_updates": 0,
                },
            )
            time.sleep(0.5)
    finally:
        for process, log in active.values():
            process.terminate()
            process.wait(timeout=20)
            log.close()


def improving(jobs, steps):
    evidence = []
    for seed, variant in jobs:
        curve = read(RUN / f"stage_b/{variant}_{seed}/curve.json")["records"]
        current = next(
            r["validation"]["composite"] for r in curve if r["step"] == steps
        )
        earlier = next(
            r["validation"]["composite"] for r in curve if r["step"] == steps - 500
        )
        evidence.append(
            {
                "seed": seed,
                "variant": variant,
                "at": steps,
                "relative_improvement_over_previous500": 1 - current / earlier,
            }
        )
    return any(
        r["relative_improvement_over_previous500"] >= 0.005 for r in evidence
    ), evidence


def main():
    setup()
    cfg = read(CONFIG)
    assert read(RUN / "stage_a/complete.json")["adaptation_stage_needed"]
    for path, digest in read(RUN / "stage_b/contract.json")["sources"].items():
        assert sha(PROJECT / path) == digest, path
    initial = {}
    for seed in cfg["seeds"]:
        folder = RUN / f"stage_b/FROZEN_{seed}"
        folder.mkdir(exist_ok=True)
        model, ema, opt, rng, state = initialize(seed)
        score = validate(ema)
        atomic_torch(
            folder / "selected.pt",
            pack(
                model,
                ema,
                opt,
                rng,
                0,
                [{"step": 0, "validation": score}],
                {"score": score["composite"], "step": 0},
            ),
        )
        save(
            folder / "status.json",
            {
                "phase": "frozen",
                "step": 0,
                "source_step": state["step"],
                "optimizer_updates": 0,
                "validation": score,
            },
        )
        initial[str(seed)] = score
    jobs = [
        (seed, variant)
        for seed in cfg["seeds"]
        for variant in ("FINANCIAL", "REHEARSAL")
    ]
    decisions = []
    final = 0
    started = time.monotonic()
    for steps in (cfg["stage_b_initial_updates"], *cfg["stage_b_extensions"]):
        round_jobs(jobs, steps)
        final = steps
        if (RUN / "STOP").exists():
            return
        extend, evidence = improving(jobs, steps)
        decisions.append(
            {"steps": steps, "validation_only_extend": extend, "evidence": evidence}
        )
        save(RUN / "stage_b/extension_decisions.json", decisions)
        if not extend:
            break
    score = {
        variant: float(
            np.mean(
                [
                    read(RUN / f"stage_b/{variant}_{seed}/curve.json")["best"]["score"]
                    for seed in cfg["seeds"]
                ]
            )
        )
        for variant in ("FINANCIAL", "REHEARSAL")
    }
    extra = score["REHEARSAL"] < score["FINANCIAL"]
    if extra:
        round_jobs([(seed, "EXTRA_FINANCIAL") for seed in cfg["seeds"]], final)
    rows = []
    for folder in sorted((RUN / "stage_b").glob("*_*")):
        if not folder.is_dir() or not (folder / "status.json").exists():
            continue
        status = read(folder / "status.json")
        rows.append(
            {
                "parent": folder.name,
                **status,
                "selected_sha256": sha(folder / "selected.pt"),
            }
        )
    save(
        RUN / "stage_b/complete.json",
        {
            "status": "complete",
            "at_utc": utc(),
            "seconds": time.monotonic() - started,
            "final_budget_per_adaptive_parent": final,
            "teacher_optimizer_updates": sum(r["step"] for r in rows),
            "extra_financial_control_run": extra,
            "validation_composites_triggering_control": score,
            "initial": initial,
            "parents": rows,
            "historical_student_updates": 0,
            "automatic_followon_campaign": False,
        },
    )
    print(read(RUN / "stage_b/complete.json"), flush=True)


if __name__ == "__main__":
    main()
