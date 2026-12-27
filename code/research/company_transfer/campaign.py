"""Finite local queue: at most two CPU workers, explicit common extensions."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

import numpy as np

from .common import CONFIG, PROJECT, RUN, read, save, utc
from .learning import assert_contract


def queue(jobs, phase):
    cfg = read(CONFIG)
    pending, running, completed = list(jobs), [], []
    folder = RUN / "logs" / phase
    folder.mkdir(parents=True, exist_ok=True)
    try:
        while pending or running:
            while pending and len(running) < cfg["workers"]:
                label, arguments = pending.pop(0)
                log_path = folder / (label + ".log")
                stream = log_path.open("a")
                process = subprocess.Popen([sys.executable, "-B", "-m", *arguments], cwd=PROJECT, env=os.environ.copy(), stdout=stream, stderr=subprocess.STDOUT)
                running.append((label, process, stream, time.monotonic()))
            remaining = []
            for label, process, stream, started in running:
                status = process.poll()
                if status is None:
                    if time.monotonic() - started > 10800:
                        raise TimeoutError(f"Three-hour malfunction guard reached: {label}")
                    remaining.append((label, process, stream, started))
                else:
                    stream.close()
                    if status:
                        raise RuntimeError(f"{label} failed with exit {status}; see {folder / (label + '.log')}")
                    completed.append(label)
                    print({"phase": phase, "completed": label, "pending": len(pending)}, flush=True)
            running = remaining
            save(RUN / "runtime_status.json", {"at": utc(), "phase": phase, "running": [{"label": label, "pid": p.pid} for label, p, _, _ in running], "pending": [j[0] for j in pending], "finished_in_phase": completed})
            if running:
                time.sleep(.5)
    finally:
        for _, process, stream, _ in running:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            stream.close()


def pretrain_extension(cfg, at):
    decisions = []
    for arm in ("SUP", "MASK", "JEPA"):
        series = [read(RUN / "pretrain" / f"{arm}_{seed}/curves.json") for seed in cfg["seeds"]]
        mean = np.mean([[v["observable_probe_mse"] for v in values] for values in series], 0)
        previous, latest = float(mean[:-1].min()), float(mean[-1])
        improvement = (previous - latest) / previous
        decisions.append({"arm": arm, "pass": at, "relative_latest_probe_improvement": improvement, "extend": bool(improvement >= cfg["pretraining_extension_relative_improvement"])})
    return decisions


def downstream_extension(cfg, at):
    from .downstream import name
    decisions = []
    for fraction in cfg["downstream_fractions"]:
        for arm in cfg["arms"]:
            series = [read(RUN / "transfer" / name(arm, seed, fraction) / "curves.json") for seed in cfg["seeds"]]
            mean = np.mean([[v["selection_mae"] for v in values] for values in series], 0)
            previous, latest = float(mean[:-1].min()), float(mean[-1])
            improvement = (previous - latest) / previous
            decisions.append({"arm": arm, "fraction": fraction, "epoch": at, "relative_latest_validation_improvement": improvement, "extend": bool(improvement >= cfg["downstream_extension_relative_improvement"])})
    return decisions


def main():
    started = time.monotonic()
    assert_contract()
    cfg = read(CONFIG)
    history = []
    passes = cfg["pretraining_base_passes"]
    while True:
        jobs = [(f"{arm}_{seed}_p{passes}", ["company_transfer.pretrain", "--arm", arm, "--seed", str(seed), "--to-pass", str(passes)]) for seed in cfg["seeds"] for arm in ("SUP", "MASK", "JEPA") if not (RUN / "pretrain" / f"{arm}_{seed}" / f"completion_to_{passes}.json").exists()]
        queue(jobs, f"pretrain_{passes}")
        decision = pretrain_extension(cfg, passes)
        history.append({"phase": "pretrain", "decision": decision})
        save(RUN / "extension_decisions.json", history)
        if passes >= cfg["pretraining_max_passes"] or not any(v["extend"] for v in decision):
            break
        passes += cfg["pretraining_evaluate_every"]
    jobs = [(f"{seed}_f{round(100 * fraction)}", ["company_transfer.baselines", "--seed", str(seed), "--fraction", str(fraction)]) for seed in cfg["seeds"] for fraction in cfg["downstream_fractions"] if not (RUN / "baselines" / f"{seed}_f{round(100*fraction):03d}/completion.json").exists()]
    queue(jobs, "statistical_controls")
    epochs = cfg["downstream_base_epochs"]
    from .downstream import name
    while True:
        jobs = [(name(arm, seed, fraction) + f"_e{epochs}", ["company_transfer.downstream", "--arm", arm, "--seed", str(seed), "--fraction", str(fraction), "--to-epoch", str(epochs)]) for fraction in cfg["downstream_fractions"] for seed in cfg["seeds"] for arm in cfg["arms"] if not (RUN / "transfer" / name(arm, seed, fraction) / f"completion_to_{epochs}.json").exists()]
        queue(jobs, f"downstream_{epochs}")
        decision = downstream_extension(cfg, epochs)
        history.append({"phase": "downstream", "decision": decision})
        save(RUN / "extension_decisions.json", history)
        if epochs >= cfg["downstream_max_epochs"] or not any(v["extend"] for v in decision):
            break
        epochs += cfg["downstream_evaluate_every"]
    save(RUN / "campaign_complete.json", {"at": utc(), "elapsed_s": time.monotonic() - started, "pretraining_passes": passes, "downstream_epochs": epochs, "pretraining_parents": 9, "downstream_parents": 36, "all_children_waited": True, "running_children": 0, "later_outcomes_scored": False})
    save(RUN / "runtime_status.json", {"at": utc(), "phase": "all_fitting_complete", "running": [], "pending": []})
    print({"all_fitting_complete": True, "pretraining_passes": passes, "downstream_epochs": epochs, "elapsed_s": time.monotonic() - started}, flush=True)


if __name__ == "__main__":
    def stop(signum, frame):
        raise KeyboardInterrupt(f"Stop requested by signal {signum}")
    signal.signal(signal.SIGTERM, stop)
    main()
