#!/usr/bin/env python3
"""Read-only training-progress monitor. Never imports or controls training."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import statistics
import time
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parents[3]
DEFAULT_RUN = PROJECT / "artifacts/research/worldline_final_2026-11-16_v1"
CONFIG = PROJECT / "config/modeling/worldline_final_2026-11-16_v1.json"
LOCAL_ZONE = ZoneInfo("Asia/Calcutta")


class Reader:
    """Only parse changed JSON; retain a good snapshot during an atomic update."""

    def __init__(self):
        self.cache = {}

    def get(self, path, default=None):
        path = Path(path)
        old = self.cache.get(path)
        try:
            info = path.stat()
            stamp = (info.st_mtime_ns, info.st_size)
            if old is not None and old[0] == stamp:
                return old[1]
            value = json.loads(path.read_text())
            self.cache[path] = (stamp, value)
            return value
        except (OSError, ValueError):
            return old[1] if old is not None else default


def alive(pid):
    try:
        if not pid or int(pid) <= 1:
            return False
        os.kill(int(pid), 0)  # Existence check only; no signal is sent.
        return True
    except PermissionError:
        return True
    except (ProcessLookupError, ValueError, TypeError):
        return False


def age_seconds(stamp, now):
    try:
        return max(
            0.0, now - datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
        )
    except (AttributeError, ValueError):
        return None


def duration(seconds):
    if seconds is None:
        return "--"
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m"
    return f"{seconds // 3600}h {(seconds % 3600) // 60:02d}m"


def completed(entry):
    return entry.get("status") in ("complete", "complete_budget")


def collect(run, cfg, reader=None, now=None, is_alive=alive):
    reader = reader or Reader()
    now = time.time() if now is None else now
    run = Path(run)
    seeds = cfg.get("seeds", [161161, 161162, 161163, 161164, 161165])
    first = set(seeds[:3])
    extra = set(seeds[3:])
    # F1=6, new F2=9, new F3=6, new F5=6. Exact reused fits count once.
    planned = 2 * len(first) + 3 * len(first) + 2 * len(first) + 3 * len(extra)
    ledger = reader.get(run / "parent_ledger.json", {}) or {}
    parents = ledger.get("parents", {})
    states = []
    for name, entry in parents.items():
        state = reader.get(run / "parents" / name / "status.json", {}) or {}
        merged = {**entry, **state, "name": name}
        states.append(merged)
    plan = max(planned, len(states))
    done = sum(completed(s) for s in states)
    running = [s for s in states if s.get("status") == "running"]
    paused = [s for s in states if s.get("status") == "paused"]
    failed = [s for s in states if "failed" in s.get("status", "")]
    active = max(
        running or paused,
        key=lambda s: s.get("updated", s.get("last_update", "")),
        default=None,
    )
    current = None
    if active is not None:
        identity = active.get("identity", {})
        steps = math.ceil(
            active.get("fit_rows", 531853) / max(1, active.get("batch_size", 256))
        )
        epoch = active.get("completed_passes", 0)
        cursor = active.get("pass_batch_cursor", 0)
        fraction = min(1.0, cursor / steps)
        requested = active.get("requested_passes", cfg.get("base_passes", 12))
        times = [
            r["pass_seconds"]
            for r in active.get("curves", [])[-3:]
            if r.get("pass_seconds", 0) > 0
        ]
        recent = age_seconds(active.get("updated", active.get("last_update")), now)
        live = is_alive(active.get("pid"))
        eta = (
            max(0.0, (requested - epoch - fraction) * statistics.median(times))
            if times and live and active.get("status") == "running"
            else None
        )
        current = {
            "name": active["name"],
            "objective": identity.get("objective", "?"),
            "view": identity.get("view", "?"),
            "backbone": identity.get("spec", {}).get("backbone", "?"),
            "seed": identity.get("seed", "?"),
            "passes": epoch + fraction,
            "requested_passes": requested,
            "updates": active.get("optimizer_updates", 0),
            "budget_updates": requested * steps,
            "checkpoint_age_seconds": recent,
            "eta_seconds": eta,
            "pid": active.get("pid"),
            "alive": live,
            "status": active.get("status"),
        }
    stage_rows = []
    for stage, title, total in (
        ("F1", "Input comparison", 2 * len(first)),
        ("F2", "Objective comparison", 3 * len(first)),
        ("F3", "GRU / TCN controls", 2 * len(first)),
        ("F5", "Five-seed confirmation", 3 * len(extra)),
    ):
        exists = (run / "stages" / (stage + ".json")).exists()
        if stage == "F1":
            members = [
                s
                for s in states
                if s.get("identity", {}).get("objective") == "SUP"
                and s.get("identity", {}).get("seed") in first
                and s.get("identity", {}).get("spec", {}).get("backbone") == "attention"
            ]
        elif stage == "F2":
            members = [
                s
                for s in states
                if s.get("identity", {}).get("objective")
                in ("FIXED", "MARKET_JEPA", "PRIOR_JEPA")
                and s.get("identity", {}).get("seed") in first
            ]
        elif stage == "F3":
            members = [
                s
                for s in states
                if s.get("identity", {}).get("spec", {}).get("backbone")
                in ("gru", "tcn")
            ]
        else:
            members = [s for s in states if s.get("identity", {}).get("seed") in extra]
        stage_rows.append(
            {
                "stage": stage,
                "title": title,
                "done": total
                if exists
                else min(total, sum(completed(s) for s in members)),
                "total": total,
                "complete": exists,
            }
        )
    cpu = reader.get(run / "classical/worker_status.json", {}) or {}
    tree_total = len(cfg.get("tree_configurations", [None] * 4)) * 6
    trees = sum(
        ".tmp." not in p.name
        for p in (run / "classical/trees").glob("configuration_*_task_*.joblib")
    )
    ridges = sum(
        (run / "classical" / (family + "_candidates.joblib")).exists()
        for family in ("RIDGE", "PCA_RIDGE")
    )
    ipca_total = len(cfg.get("ipca_ranks", [1, 3]))
    ipca = sum(
        ".tmp." not in p.name for p in (run / "classical/IPCA").glob("rank_*.joblib")
    )
    readouts = (reader.get(run / "readout_ledger.json", {}) or {}).get("fits", {})
    head_done = sum(completed(s) for s in readouts.values())
    head_active = [name for name, s in readouts.items() if s.get("status") == "running"]
    scorecards = len(list((run / "scores").glob("*/complete.json")))
    calibration = len(list((run / "M6/calibration").glob("*.json")))
    stress = len(list((run / "M6/test").glob("*.json")))
    acceleration = reader.get(run / "acceleration_freeze.json", {}) or {}
    parallel = (reader.get(Path(acceleration["stage"]) / "progress.json", {}) or {}
                if acceleration.get("stage") else {})
    if parallel:
        parallel = dict(parallel)
        launch = reader.get(Path(acceleration["stage"]) / "launch.json", {}) or {}
        if launch.get("pid"):
            parallel["alive"] = is_alive(launch["pid"])
            if parallel.get("status") == "running" and not parallel["alive"]:
                parallel["status"] = "stopped"
    tail = ""
    for name in ("campaign.log", "cloud_controller.log"):
        try:
            with (run / name).open("rb") as log:
                log.seek(0, 2)
                log.seek(max(0, log.tell() - 4096))
                tail += log.read().decode(errors="replace")
        except OSError:
            pass
    success = (
        (run / "PHASE1_MANIFEST.json").exists()
        and "'phase1': 'complete'" in tail
        and "'worker_finished': True" in tail
    )
    return {
        "time_local": datetime.fromtimestamp(now, LOCAL_ZONE).strftime(
            "%d %b %H:%M:%S IST"
        ),
        "run": str(run),
        "fit_done": done,
        "fit_total": plan,
        "fit_left": max(0, plan - done),
        "fit_queued": max(0, plan - len(states)),
        "fit_running": len(running),
        "fit_failed": len(failed),
        "fit_paused": len(paused),
        "current": current,
        "stages": stage_rows,
        "selected_view": (reader.get(run / "selections/F1_view.json", {}) or {}).get(
            "view", "pending"
        ),
        "cpu_status": cpu.get("status", "not started"),
        "cpu_alive": is_alive(cpu.get("pid")),
        "cpu_pid": cpu.get("pid"),
        "trees_done": trees,
        "trees_total": tree_total,
        "ridge_done": ridges,
        "ipca_done": ipca,
        "ipca_total": ipca_total,
        "readout_done": head_done,
        "readout_total": 30,
        "readout_active": head_active,
        "scorecards": scorecards,
        "calibration_done": calibration,
        "calibration_total": 8 * 64,
        "stress_done": stress,
        "stress_total": 11 * 128,
        "parallel_change": parallel,
        "evaluation_complete": success,
        "training_complete": (run / "training_complete.json").exists(),
        "recent_done": [
            {"name": s["name"], "passes": s.get("completed_passes", 0)}
            for s in sorted(states, key=lambda s: s.get("updated", ""), reverse=True)
            if completed(s)
        ][:3],
    }


def render(snapshot, width=90, details=False):
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    bar_width = max(8, min(26, width // 3))

    def row(label, done, total, extra="", color="cyan"):
        fraction = min(1.0, max(0.0, done / max(total, 1)))
        filled = round(fraction * bar_width)
        text = Text(f"{label:<14} ")
        text.append("█" * filled, color)
        text.append("░" * (bar_width - filled), "grey35")
        text.append(f" {done:g}/{total:g}  {fraction:3.0%}", "bold")
        if extra:
            text.append("  " + extra, "dim")
        return text

    title = Table.grid(expand=True)
    title.add_column(ratio=1)
    title.add_column(justify="right")
    title.add_row(
        Text("WORLDLINE · training progress", style="bold cyan"), snapshot["time_local"]
    )
    state = "COMPLETE" if snapshot["evaluation_complete"] else "RUNNING"
    lines = [
        title,
        Text(
            f"Current comparison campaign · {state} · input view {snapshot['selected_view']}",
            style="dim",
        ),
        Text(""),
    ]
    lines.append(
        row(
            "Model fits",
            snapshot["fit_done"],
            snapshot["fit_total"],
            f"{snapshot['fit_left']} left",
        )
    )
    lines.append(
        Text(
            f"  {snapshot['fit_running']} active · {snapshot['fit_queued']} not started · {snapshot['fit_failed']} failed",
            style="dim",
        )
    )
    current = snapshot["current"]
    if current:
        lines += [
            Text(""),
            Text(
                f"{current['objective']} · {current['backbone']} · {current['view']} · seed {current['seed']}",
                style="bold",
            ),
        ]
        lines.append(
            row(
                "Current fit",
                round(current["passes"], 2),
                current["requested_passes"],
                color="green",
            )
        )
        health = (
            "running"
            if current["alive"] and current["status"] == "running"
            else "paused / stopped"
        )
        age = current["checkpoint_age_seconds"]
        lines.append(
            Text(
                f"  {current['updates']:,}/{current['budget_updates']:,} steps · fit ETA ~{duration(current['eta_seconds'])}",
                style="dim",
            )
        )
        lines.append(
            Text(
                f"  GPU worker {health} · checkpoint {duration(age)} ago",
                style="yellow" if age is not None and age > 180 else "dim",
            )
        )
    elif snapshot["readout_active"]:
        lines.append(
            Text("\nCurrent: frozen-state readout fitting", style="bold green")
        )
    elif snapshot["training_complete"] and not snapshot["evaluation_complete"]:
        lines.append(
            Text(
                "\nForecasters fitted · evaluation / calibration / M6 in progress",
                style="green",
            )
        )
    phases = "   ".join(
        f"{s['stage']} {s['done']}/{s['total']}" for s in snapshot["stages"]
    )
    lines += [Text(""), Text(phases, style="dim"), Text("")]
    lines.append(
        row("Readout fits", snapshot["readout_done"], snapshot["readout_total"])
    )
    lines.append(
        row(
            "Tree fits",
            snapshot["trees_done"],
            snapshot["trees_total"],
            color="magenta",
        )
    )
    cpu_health = snapshot["cpu_status"]
    if cpu_health == "running" and not snapshot["cpu_alive"]:
        cpu_health = "stopped; inspect baseline log"
    lines.append(
        Text(
            f"  CPU {cpu_health} · ridge families {snapshot['ridge_done']}/2 · IPCA {snapshot['ipca_done']}/{snapshot['ipca_total']}",
            style="dim",
        )
    )
    lines.append(
        Text(
            f"Evaluation: {snapshot['scorecards']} scorecards · M6 calibration {snapshot['calibration_done']}/{snapshot['calibration_total']} · stress {snapshot['stress_done']}/{snapshot['stress_total']}",
            style="dim",
        )
    )
    parallel = snapshot.get("parallel_change") or {}
    if parallel:
        lines.append(row("Parallel M6", parallel["completed"], parallel["total"], color="cyan"))
        if parallel.get("status") == "running":
            count, seconds = parallel["completed"], parallel.get("seconds", 0)
            eta = seconds * (parallel["total"] - count) / count if count else None
            lines.append(Text(f"  Two CPU workers · cases prepared alongside scoring · ETA ~{duration(eta)}", style="dim"))
        elif parallel.get("status") == "superseded":
            lines.append(Text("  Extra CPU workers stopped; canonical evaluator has all test cases", style="dim"))
        elif parallel.get("status") == "stopped":
            lines.append(Text("  Extra CPU worker stopped; inspect its log. Canonical evaluator is separate.", style="yellow"))
        else:
            lines.append(Text("  CPU case preparation finished; original evaluator completes aggregation", style="dim"))
    if details:
        lines.append(Text("\nStages", style="bold"))
        lines.extend(
            Text(f"  {s['stage']}: {s['title']} ({s['done']}/{s['total']})")
            for s in snapshot["stages"]
        )
        lines.append(Text("\nRecent completed fits", style="bold"))
        lines.extend(
            Text(f"  {s['name']} · {s['passes']} passes", style="dim")
            for s in snapshot["recent_done"]
        )
    lines += [
        Text(""),
        Text(
            "Saved checkpoints only; matched fits may extend from 12 to 24 passes.",
            style="dim",
        ),
        Text(
            "Counts cover this campaign; final refits follow architecture review.",
            style="dim",
        ),
        Text(
            "Ctrl+C closes this monitor only. Training keeps running.",
            style="bold green",
        ),
    ]
    return Panel(Group(*lines), border_style="cyan", padding=(0, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument(
        "--refresh", type=float, default=3.0, help="Refresh seconds (default 3)"
    )
    parser.add_argument(
        "--once", action="store_true", help="Print one snapshot and exit"
    )
    parser.add_argument(
        "--json", action="store_true", help="Print one machine-readable snapshot"
    )
    parser.add_argument(
        "--details", action="store_true", help="Show phase names and recent fits"
    )
    args = parser.parse_args()
    if not args.run.is_dir():
        parser.error(f"Run folder does not exist: {args.run}")
    if args.refresh < 0.5:
        parser.error("Use a refresh interval of at least 0.5 seconds")
    reader = Reader()
    cfg = reader.get(CONFIG, {})
    if args.json:
        print(json.dumps(collect(args.run, cfg, reader), indent=2))
        return
    from rich.console import Console
    from rich.live import Live

    console = Console(highlight=False)
    if args.once or not console.is_terminal:
        console.print(
            render(collect(args.run, cfg, reader), console.width, args.details)
        )
        return
    try:
        with Live(
            console=console, screen=True, auto_refresh=False, vertical_overflow="crop"
        ) as live:
            while True:
                snapshot = collect(args.run, cfg, reader)
                live.update(render(snapshot, console.width, args.details), refresh=True)
                if snapshot["evaluation_complete"]:
                    break
                time.sleep(args.refresh)
        console.print(render(snapshot, console.width, args.details))
    except KeyboardInterrupt:
        console.print(
            "Monitor closed. Training and baseline workers keep running.", style="green"
        )


if __name__ == "__main__":
    main()
