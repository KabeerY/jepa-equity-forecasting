"""Bounded local process runner and immutable common-support evaluation."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .baselines import ARMS, Controls
from .evaluation import date_scores, evaluate, json_finite, paired_blocks
from .model import CompanyModel
from .training import save_json, source_identity

SEEDS = (61111, 61112, 61113, 61114, 61115)


def launch(project, run, *, workers=3):
    """Three single-thread local workers; not agents. Stops children on interruption."""
    project, run = Path(project), Path(run)
    gate = json.loads((run / "campaign_gate.json").read_text())
    if not gate["passed"] or gate["code_hash"] != source_identity():
        raise ValueError("Code/data preflight has not qualified this campaign")
    arms = [a for a in ("D", "K", "FIXED", "EMA", "MULTI") if a in gate["qualified_arms"]]
    pending = [(a, s, False) for s in SEEDS for a in arms]
    pending += [("K", s, True) for s in SEEDS]
    directory = run / "worker_logs"
    directory.mkdir(parents=True, exist_ok=True)
    active, complete = [], []
    prior = {}

    def stop(signum, frame):
        for child, _stream, *_ in active:
            if child.poll() is None:
                child.terminate()
        for child, stream, *_ in active:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
            stream.close()
        raise KeyboardInterrupt("Campaign children stopped; completed/checkpointed runs retained")

    for name in (signal.SIGINT, signal.SIGTERM):
        prior[name] = signal.signal(name, stop)
    try:
        while pending or active:
            while pending and len(active) < workers:
                arm, seed, price = pending.pop(0)
                label = "K_PRICE_ONLY" if price else arm
                output = run / "fits" / label / f"seed_{seed}"
                contract = output / "contract.json"
                result = output / "fit_result.json"
                if result.exists() and json.loads(result.read_text())["status"] == "complete":
                    if json.loads(contract.read_text())["code_hash"] != gate["code_hash"]:
                        raise ValueError("Existing full fit has a different frozen source")
                    complete.append({"arm": label, "seed": seed, "already_complete": True})
                    continue
                cmd = [
                    sys.executable,
                    "-B",
                    "-m",
                    "worldline_models.company_response_v3_1.run",
                    "train",
                    "--project",
                    str(project),
                    "--run",
                    str(run),
                    "--arm",
                    arm,
                    "--seed",
                    str(seed),
                    "--steps",
                    "2000",
                    "--output",
                    str(output),
                    "--device",
                    gate["selected_device"],
                ]
                if price:
                    cmd.append("--price-only")
                stream = (directory / f"{label}_{seed}.log").open("a")
                child = subprocess.Popen(
                    cmd, cwd=project, env=os.environ.copy(), stdout=stream, stderr=subprocess.STDOUT
                )
                active.append((child, stream, label, seed))
                print(json.dumps({"started": label, "seed": seed, "pid": child.pid}), flush=True)
            remaining = []
            for child, stream, arm, seed in active:
                code = child.poll()
                if code is None:
                    remaining.append((child, stream, arm, seed))
                else:
                    stream.close()
                    if code:
                        raise RuntimeError(f"Worker failed: {arm} seed {seed}; inspect worker_logs")
                    complete.append({"arm": arm, "seed": seed, "returncode": code})
                    print(json.dumps({"completed": arm, "seed": seed}), flush=True)
            active = remaining
            save_json(
                run / "processes.json",
                {
                    "controller_pid": os.getpid(),
                    "active": [{"pid": c.pid, "arm": a, "seed": s} for c, _, a, s in active],
                    "completed": complete,
                    "pending": len(pending),
                },
            )
            if active:
                time.sleep(1)
    finally:
        for child, stream, *_ in active:
            if child.poll() is None:
                child.terminate()
            stream.close()
        for name, handler in prior.items():
            signal.signal(name, handler)


def load_model(data, directory):
    directory = Path(directory)
    contract = json.loads((directory / "contract.json").read_text())
    if contract["data_hash"] != data.version_hash or contract["code_hash"] != source_identity():
        raise ValueError("Replay requires the frozen data and exact source revision")
    model = CompanyModel(data.stats, contract["arm"])
    saved = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
    if saved["contract_hash"] != contract["contract_hash"] or saved["step"] != contract["steps"]:
        raise ValueError("Incomplete or mismatched model checkpoint")
    expected = json.loads((directory / "fit_result.json").read_text())["checkpoint_sha256"]
    if hashlib.sha256((directory / "last.pt").read_bytes()).hexdigest() != expected:
        raise ValueError("Checkpoint bytes changed")
    model.load_state_dict(saved["model"])
    model.price_only = contract["price_only"]
    return model.eval(), expected


def score_campaign(data, run):
    run = Path(run)
    torch.set_num_threads(1)
    controls = Controls(data)
    entries = [(a, controls.model(a), "fit-only classical control") for a in ARMS]
    for directory in sorted((run / "fits").glob("*/seed_*")):
        if not (directory / "fit_result.json").exists():
            continue
        model, sha = load_model(data, directory)
        entries.append((directory.parent.name + "/" + directory.name, model, sha))
    for label, model, identity in entries:
        for stage in ("select", "calibrate", "score"):
            output = run / "scores" / label / f"{stage}.npz"
            if output.exists():
                manifest = json.loads(output.with_suffix(".json").read_text())
                if (
                    manifest["data_hash"] != data.version_hash
                    or manifest["forecaster"] != identity
                    or manifest.get("code_hash") != source_identity()
                    or manifest["score_sha256"] != hashlib.sha256(output.read_bytes()).hexdigest()
                ):
                    raise ValueError(
                        "Existing scores changed or refer to another model/data contract"
                    )
                continue
            evaluate(data, model, controls, data.stages[stage], output, identity=identity)
    return report(data, run)


def report(data, run):
    run = Path(run)
    groups = {}
    masks, origins = None, None
    for file in sorted((run / "scores").glob("**/select.json")):
        relative = file.parent.relative_to(run / "scores")
        group = relative.parts[0]
        select = json.loads(file.read_text())["summary"]
        score = json.loads((file.parent / "score.json").read_text())["summary"]
        with np.load(file.parent / "score.npz") as values:
            if masks is None:
                masks, origins = values["valid"].copy(), values["origins"].copy()
            else:
                np.testing.assert_array_equal(masks, values["valid"])
                np.testing.assert_array_equal(origins, values["origins"])
            ds = date_scores(values["values"], values["valid"], data.fit_assets)
        groups.setdefault(group, []).append((select, score, ds))
    selected = min(groups, key=lambda a: np.mean([v[0]["fit_issuers"]["F"] for v in groups[a]]))
    table = {}
    for group, rows in groups.items():
        table[group] = {
            "parents": len(rows),
            "validation_F": float(np.mean([v[0]["fit_issuers"]["F"] for v in rows])),
            "score_F": float(np.mean([v[1]["fit_issuers"]["F"] for v in rows])),
            "joint_F": float(np.mean([v[1]["heldout_joint_F"] for v in rows])),
            "horizons": {
                str(h): {
                    metric: float(
                        np.mean([v[1]["fit_issuers"]["horizons"][str(h)][metric] for v in rows])
                    )
                    for metric in (
                        "raw_crps",
                        "median_absolute_error",
                        "no_change_absolute_error",
                        "sign_brier",
                        "sign_base_brier",
                        "cover80",
                        "width80",
                    )
                }
                for h in (1, 5, 20)
            },
        }
    comparisons = {}
    for left, right in (
        ("EMA", "K"),
        ("EMA", "FIXED"),
        ("EMA", "MULTI"),
        ("K", "D"),
        ("K", "K_PRICE_ONLY"),
    ):
        if left not in groups or right not in groups:
            continue
        # Paired seeds are averaged first. Two issue leads were already averaged per date.
        delta = np.mean([r[2] for r in groups[left]], 0) - np.mean([r[2] for r in groups[right]], 0)
        comparisons[left + "_minus_" + right] = {
            str(block): paired_blocks(delta, origins, block=block) for block in (20, 60, 120)
        }
    result = json_finite(
        {
            "selected_by_validation": selected,
            "models": table,
            "paired_date_differences": comparisons,
            "common_support_verified": True,
            "source_hash": source_identity(),
            "data_hash": data.version_hash,
            "scope": "inspected early development; no later confirmation or economic-change claim",
        }
    )
    save_json(run / "results.json", result)
    return result
