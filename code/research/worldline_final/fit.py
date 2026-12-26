"""Finite complete-pass parents with exact mid-pass continuation and two selectors."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import signal
import time

import numpy as np
import torch

from .common import CONFIG, RUN, read, save, setup, sha, utc
from .data import Dataset
from .metrics import validate
from .model import serving_state
from .training import (
    epoch_order,
    fit_dataset,
    make_model,
    model_spec,
    optimizer_for,
    restore_checkpoint,
    save_checkpoint,
    step,
    synchronize,
)

STOP_REQUESTED = False


def request_stop(_signum=None, _frame=None):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def identity(view, objective, seed, backbone="attention", **geometry):
    spec = model_spec(backbone=backbone, **geometry)
    return {
        "view": view,
        "objective": objective,
        "seed": int(seed),
        "spec": spec,
        "implementation_freeze_sha256": sha(RUN / "implementation_freeze.json"),
        "data_manifest_sha256": sha(RUN / "data_manifest.json"),
        "optimizer_schedule": "constant AdamW; full fixed-order passes; common 100-step observable warmup",
    }


def parent_id(item):
    digest = hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()[:10]
    return f"{item['objective']}_{item['view']}_{item['spec']['backbone']}_{item['seed']}_{digest}"


def register(item, stage):
    path = RUN / "parent_ledger.json"
    ledger = read(path) if path.exists() else {"maximum": 48, "parents": {}}
    name = parent_id(item)
    if name in ledger["parents"]:
        assert ledger["parents"][name]["identity"] == item
        if stage not in ledger["parents"][name]["stages"]:
            ledger["parents"][name]["stages"].append(stage)
    else:
        assert len(ledger["parents"]) < ledger["maximum"], "Parent budget exhausted"
        ledger["parents"][name] = {
            "identity": item,
            "stages": [stage],
            "registered": utc(),
            "status": "registered",
            "optimizer_updates": 0,
        }
    save(path, ledger)
    return name


def update_ledger(name, **fields):
    path = RUN / "parent_ledger.json"
    ledger = read(path)
    ledger["parents"][name].update(fields)
    save(path, ledger)


def export(path, model, item, record):
    temporary = path.with_suffix(".tmp.pt")
    torch.save(
        {
            "identity": item,
            "spec": model.spec,
            "state_dict": serving_state(model),
            "validation": record,
            "training_only": False,
            "source_view": item["view"],
            "source_end": "2026-08-27",
        },
        temporary,
    )
    temporary.replace(path)


def coefficient(item):
    if item["objective"] == "SUP":
        return 0.0
    key = "gradient_calibration_" + item["view"]
    calibration = read(RUN / "F0/PASS.json")[key]
    assert calibration["specification"] == item["spec"], (
        "Uncalibrated auxiliary geometry"
    )
    return calibration["objectives"][item["objective"]]["coefficient"]


def train_to(item, passes, stage, device="mps"):
    cfg = read(CONFIG)
    assert cfg["base_passes"] <= passes <= cfg["max_passes"]
    assert (RUN / "F0/PASS.json").exists() and (
        RUN / "implementation_freeze.json"
    ).exists()
    name = register(item, stage)
    folder = RUN / "parents" / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "status.json").exists():
        status = read(folder / "status.json")
        if status.get("completed_passes", 0) >= passes:
            return status
        assert status["status"] != "failed_numerical", (
            "Failed parent requires explicit defect review"
        )
    setup(item["seed"])
    data, ids = fit_dataset(item["view"], item["spec"]["history"])
    selection = Dataset(
        "select", item["view"], item["spec"]["history"], source=data.source
    )
    model = make_model(item["spec"], device)
    opt = optimizer_for(model)
    rng = np.random.default_rng(item["seed"])
    epoch, cursor, updates = 0, 0, 0
    order, records = None, []
    best = {"serving_score": float("inf"), "response_score": float("inf")}
    checkpoint = folder / "resume.pt"
    if checkpoint.exists():
        state = restore_checkpoint(checkpoint, model, opt, rng, device)
        assert state["identity"] == item
        epoch, cursor, updates = state["epoch"], state["cursor"], state["updates"]
        order, records, best = state["order"], state["records"], state["best"]
    weight = coefficient(item)
    started = time.monotonic()

    def persist(state_name):
        synchronize(device)
        save_checkpoint(
            checkpoint,
            model,
            opt,
            epoch=epoch,
            cursor=cursor,
            order=order,
            rng=rng,
            records=records,
            updates=updates,
            spec=item["spec"],
            identity=item,
            best=best,
        )
        status = {
            "name": name,
            "identity": item,
            "status": state_name,
            "pid": os.getpid(),
            "device": device,
            "updated": utc(),
            "completed_passes": epoch,
            "pass_batch_cursor": cursor,
            "requested_passes": passes,
            "optimizer_updates": updates,
            "coefficient": weight,
            "best": best,
            "fit_rows": len(ids),
            "batch_size": cfg["batch_size"],
            "curves": records,
        }
        save(folder / "status.json", status)
        update_ledger(
            name,
            status=state_name,
            optimizer_updates=updates,
            completed_passes=epoch,
            device=device,
            last_update=utc(),
        )
        return status

    persist("running")
    try:
        while epoch < passes:
            if order is None:
                order = epoch_order(ids, rng, cfg["batch_size"])
                cursor = 0
            summary = []
            pass_started = time.monotonic()
            while cursor < len(order):
                if STOP_REQUESTED or (RUN / "PAUSE_REQUESTED").exists():
                    return persist("paused")
                stats = step(
                    model,
                    opt,
                    data,
                    order[cursor],
                    item["objective"],
                    weight,
                    updates,
                    device,
                )
                cursor += 1
                updates += 1
                summary.append(stats)
                if updates % cfg["checkpoint_updates"] == 0:
                    persist("running")
            # Every pass reaches every eligible issuer/date exactly once.
            result = validate(model, selection, device)
            result.update(
                pass_number=epoch + 1,
                optimizer_updates=updates,
                fit_step_mean={
                    k: float(np.mean([v[k] for v in summary])) for k in summary[0]
                }
                if summary
                else {},
                pass_seconds=time.monotonic() - pass_started,
                note="fit-step mean covers post-resume portion if mid-pass resumed",
            )
            records.append(result)
            for criterion, filename in (
                ("serving_score", "best_serving.pt"),
                ("response_score", "best_response.pt"),
            ):
                if result[criterion] < best[criterion]:
                    best[criterion] = result[criterion]
                    best[criterion + "_pass"] = epoch + 1
                    export(folder / filename, model, item, result)
            epoch += 1
            order, cursor = None, 0
            persist("running" if epoch < passes else "complete_budget")
            print(
                {
                    "parent": name,
                    "pass": epoch,
                    "requested": passes,
                    "serving": result["serving_score"],
                    "response": result["response_score"],
                    "elapsed_seconds": round(time.monotonic() - started, 1),
                },
                flush=True,
            )
        return persist("complete_budget")
    except (FloatingPointError, RuntimeError) as exc:
        persist("failed_numerical")
        save(
            folder / "failure.json",
            {
                "at": utc(),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "updates_attempted": updates + 1,
            },
        )
        raise
    finally:
        model = opt = data = selection = None
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()


def install_signal_handlers():
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
