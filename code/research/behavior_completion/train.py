"""Finite paired parents with immutable checkpoints, exact resume and point exports."""

from __future__ import annotations

import argparse
import random
import signal
import time

import numpy as np
import torch

from information_expansion.campaign import repair_head
from information_expansion.controls import read_samples
from information_expansion.model import tensor_history

from .common import (
    CONFIG,
    RUN,
    check_fit_contract,
    read,
    save,
    save_torch,
    setup,
    sha,
    utc,
)
from .data import TrainingData
from .model import initialize, update
from .schedule import WEIGHTS

STOP_REQUESTED = False


def request_stop(*_):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def kind_of(cell):
    return (
        "jepa"
        if cell.startswith("JEPA")
        else "fixed"
        if cell.startswith("FIXED")
        else "none"
    )


def load_schedule(seed):
    with np.load(RUN / "schedules" / f"{seed}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def payload(
    model, optimizer, cursor, weight, selection, contract, schedule_hash, elapsed=0.0
):
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cursor": cursor,
        "auxiliary_weight": weight,
        "selection": selection,
        "contract_sha256": contract,
        "schedule_sha256": schedule_hash,
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
        "elapsed_active_seconds": elapsed,
    }


def restore(value, model, optimizer, contract, schedule_hash):
    assert (
        value["contract_sha256"] == contract
        and value["schedule_sha256"] == schedule_hash
    )
    model.load_state_dict(value["model"])
    optimizer.load_state_dict(value["optimizer"])
    torch.set_rng_state(value["torch_rng"])
    np.random.set_state(value["numpy_rng"])
    random.setstate(value["python_rng"])
    return int(value["cursor"]), float(value["auxiliary_weight"]), value["selection"]


def checkpoint(path, value, pointer="resume.json"):
    name = f"step_{value['cursor']:06d}.pt"
    file = path / "checkpoints" / name
    save_torch(file, value)
    receipt = {
        "file": str(file.relative_to(path)),
        "sha256": sha(file),
        "cursor": value["cursor"],
    }
    save(path / pointer, receipt)
    return receipt


def load_checkpoint(path, pointer="resume.json"):
    receipt = read(path / pointer)
    file = path / receipt["file"]
    assert sha(file) == receipt["sha256"], "Checkpoint checksum mismatch"
    value = torch.load(file, map_location="cpu", weights_only=False)
    assert value["cursor"] == receipt["cursor"]
    return value


def predict(model, view, data, mode):
    output = np.full((len(data["issue"]), 8), np.nan, np.float32)
    state = np.empty((len(output), 64), np.float32)
    model.eval()
    with torch.no_grad():
        for issue in np.unique(data["issue"]):
            ids = np.flatnonzero(data["issue"] == issue)
            for rows in np.array_split(ids, max(1, int(np.ceil(len(ids) / 128)))):
                h = tensor_history(view.history(int(issue), mode, data["asset"][rows]))
                result = model.serve(h)
                output[rows] = result["observable"].numpy()
                state[rows] = result["state"].numpy()
    return output, state


def selection_score(prediction, data, view, norm):
    truth = (data["targets"] - norm["target_center"]) / norm["target_scale"]
    valid = np.isfinite(truth)
    mask = view.fit[data["asset"]] & view.canonical[data["asset"]]
    values = []
    for issue in np.unique(data["issue"][mask]):
        take = mask & (data["issue"] == issue)
        weights = valid[take] * WEIGHTS
        error = (prediction[take] - np.nan_to_num(truth[take])) ** 2
        values.append((error * weights).sum() / weights.sum())
    result = float(np.mean(values))
    if not np.isfinite(result):
        raise ValueError("Nonfinite selection score; stop without retuning")
    return result


def export_and_repair(model, data, cell, path):
    path.mkdir(parents=True, exist_ok=True)
    samples = {fold: read_samples("broad", fold) for fold in data.view.folds}
    states = {}
    for fold, sample in samples.items():
        pred, states[fold] = predict(model, data.view, sample, cell[-1])
        np.savez_compressed(
            path / f"{fold}_outputs.npz",
            observable=pred * np.asarray(data.norm["target_scale"])
            + data.norm["target_center"],
            state=states[fold],
            issue=sample["issue"],
            asset=sample["asset"],
        )
    repair_head(states, samples, data.view, path, read(CONFIG)["ridge_penalties"])
    save(
        path / "output_manifest.json",
        {
            "files": {p.name: sha(p) for p in sorted(path.glob("*.npz"))},
            "repair_exposure_anchor": "historical beta bypass, future-minus-old target; do not credit latent alone",
            "repair_hyperparameters_fit_and_2019_only": True,
        },
    )


def main(cell, seed):
    setup()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    config = read(CONFIG)
    assert (
        config["execution_authorized"]
        and cell in config["cells"]
        and seed in config["seeds"]
    )
    contract = check_fit_contract()
    path = RUN / "parents" / f"{cell}_{seed}"
    path.mkdir(parents=True, exist_ok=True)
    if (path / "complete.json").exists():
        assert read(path / "complete.json")["contract_sha256"] == contract
        print({"already_complete": path.name}, flush=True)
        return 0
    data = TrainingData()
    schedule = load_schedule(seed)
    schedule_hash = sha(RUN / "schedules" / f"{seed}.npz")
    steps = len(schedule["issue"])
    per_pass = int(schedule["steps_per_pass"])
    assert steps == 3 * per_pass
    model, optimizer = initialize(seed)
    # All six cells within a seed have identical starting tensors.
    import hashlib

    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.cpu().numpy().tobytes())
    save(
        path / "initial.json",
        {
            "tensor_sha256": digest.hexdigest(),
            "seed": seed,
            "cell": cell,
            "schedule_sha256": schedule_hash,
            "contract_sha256": contract,
            "total_steps": steps,
        },
    )
    cursor, weight, selection = (
        0,
        0.0,
        {"best_score": None, "best_step": None, "records": []},
    )
    elapsed_before = 0.0
    if (path / "resume.json").exists():
        saved = load_checkpoint(path)
        cursor, weight, selection = restore(
            saved, model, optimizer, contract, schedule_hash
        )
        elapsed_before = saved["elapsed_active_seconds"]
    else:
        checkpoint(
            path,
            payload(model, optimizer, 0, weight, selection, contract, schedule_hash),
        )
    started = time.monotonic()
    val = read_samples("broad", "select")
    for step in range(cursor, steps):
        batch = data.batch(schedule, step, cell[-1])
        weight, record = update(
            model,
            optimizer,
            batch,
            kind_of(cell),
            weight,
            step,
            diagnostic=(step % 1000 == 0),
        )
        cursor = step + 1
        if cursor % 1000 == 0 or cursor in (2000, steps):
            save(
                path / "progress.json",
                {
                    "cell": cell,
                    "seed": seed,
                    "step": cursor,
                    "total_steps": steps,
                    "active_seconds": elapsed_before + time.monotonic() - started,
                    "auxiliary_weight": weight,
                    **record,
                },
            )
            print(
                {
                    "parent": path.name,
                    "step": cursor,
                    "total": steps,
                    "observable": record["observable_loss"],
                },
                flush=True,
            )
        boundary = cursor % per_pass == 0
        if boundary:
            pred, _ = predict(model, data.view, val, cell[-1])
            score = selection_score(pred, val, data.view, data.norm)
            selection["records"].append(
                {"step": cursor, "pass": cursor // per_pass, "selection_loss": score}
            )
            if selection["best_score"] is None or score < selection["best_score"]:
                selection["best_score"], selection["best_step"] = score, cursor
            save(path / "learning_curve.json", selection)
        elapsed = elapsed_before + time.monotonic() - started
        stop = (
            STOP_REQUESTED
            or (RUN / "STOP").exists()
            or elapsed > config["per_parent_active_budget_seconds"]
        )
        if cursor % 1000 == 0 or boundary or cursor == 2000 or stop:
            receipt = checkpoint(
                path,
                payload(
                    model,
                    optimizer,
                    cursor,
                    weight,
                    selection,
                    contract,
                    schedule_hash,
                    elapsed,
                ),
            )
            if boundary and selection["best_step"] == cursor:
                save(path / "selected.json", receipt)
            if cursor == 2000:
                save(path / "diagnostic_2000.json", receipt)
            if cursor == steps:
                save(path / "final.json", receipt)
        if stop:
            save(
                path / "stopped.json",
                {
                    "step": cursor,
                    "reason": "clean stop or fixed active-time budget",
                    "at_utc": utc(),
                },
            )
            return 75
    selected = load_checkpoint(path, "selected.json")
    model.load_state_dict(selected["model"])
    export_and_repair(model, data, cell, path)
    save(
        path / "complete.json",
        {
            "status": "complete",
            "cell": cell,
            "seed": seed,
            "optimizer_updates": steps,
            "passes": 3,
            "selected_step": selection["best_step"],
            "selection_loss": selection["best_score"],
            "last_selection_still_improving": selection["best_step"] == steps,
            "contract_sha256": contract,
            "active_seconds": elapsed_before + time.monotonic() - started,
            "workers_remaining": 0,
            "at_utc": utc(),
        },
    )
    print({"complete": path.name, "selected_step": selection["best_step"]}, flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    raise SystemExit(main(args.cell, args.seed))
