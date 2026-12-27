"""Real corrected-pipeline timing, teacher probes, exact resume and score I/O."""

from __future__ import annotations

import copy
import json
import random
import subprocess
import sys
import time

import numpy as np
import torch

from .common import PROJECT, RUN, read, save, setup, sha, utc
from .data import TrainingData
from .model import initialize, update
from .train import (
    checkpoint,
    export_and_repair,
    kind_of,
    load_checkpoint,
    load_schedule,
    payload,
    predict,
    restore,
    selection_score,
)
from information_expansion.controls import read_samples


def tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(tree_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(
            tree_equal(x, y) for x, y in zip(a, b, strict=True)
        )
    return a == b


def teacher_probe(model, data, schedule):
    features, labels, dates = [], [], []
    model.eval()
    with torch.no_grad():
        for i in range(128):
            batch = data.batch(schedule, i, "R")
            pool = schedule["pool"][i]
            pool = pool[pool >= 0]
            features.append(model.teacher(batch["future"]).numpy())
            labels.append(data.data["targets"][pool, 3:5])
            dates.extend(
                [str(data.view.sessions[int(schedule["issue"][i])])] * len(pool)
            )
    x = np.concatenate(features).astype(float)
    y = np.concatenate(labels)
    fit = np.asarray(dates) < "2015-01-01"
    mean = x[fit].mean(0)
    scale = np.maximum(x[fit].std(0), 1e-5)
    design = np.c_[np.ones(len(x)), ((x - mean) / scale).clip(-10, 10)]
    result = {}
    for k, name in enumerate(("future_log_rms", "future_log_activity")):
        good = np.isfinite(y[:, k])
        train = fit & good
        test = ~fit & good
        target_mean = y[train, k].mean()
        penalty = np.eye(design.shape[1]) * 0.01
        penalty[0, 0] = 0
        z = design[train]
        coef = np.linalg.solve(
            z.T @ z / len(z) + penalty, z.T @ (y[train, k] - target_mean) / len(z)
        )
        pred = design[test] @ coef + target_mean
        mse = np.mean((pred - y[test, k]) ** 2)
        baseline = np.mean((y[test, k] - target_mean) ** 2)
        result[name] = {
            "r2_vs_fit_mean": float(1 - mse / baseline),
            "fit_rows": int(train.sum()),
            "held_fit_date_rows": int(test.sum()),
            "prediction_mse": float(mse),
        }
    batch = data.batch(schedule, 0, "R")
    with torch.no_grad():
        a = model.teacher(batch["future"])
        changed = copy.deepcopy(batch["future"])
        changed["stock"][..., 8] += float(
            np.log(2) / data.norm["future_activity_scale"]
        )
        b = model.teacher(changed)
    result["fixed_returns_volume_doubling_max_target_difference"] = float(
        (a - b).abs().max()
    )
    # Across-date trace variance includes a varying common market component.
    stacked = np.stack(features)
    result["teacher_within_date_variance"] = float(stacked.var(1).mean())
    result["teacher_between_date_mean_variance"] = float(stacked.mean(1).var(0).mean())
    result["scope"] = (
        "Fit-only diagnostic: decode pre-2015 packets, test on 2015–2018 fit issuers; no candidate selection or financial development read."
    )
    return result


def resume_check(data, schedule, path):
    contract = "disposable-exact-resume"
    schedule_hash = sha(RUN / "schedules/141141.npz")
    a, oa = initialize(141153)
    wa = 0.0
    for step in range(26):
        wa, _ = update(a, oa, data.batch(schedule, step, "R"), "jepa", wa, step)
    expected_rng = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    b, ob = initialize(141153)
    wb = 0.0
    for step in range(23):
        wb, _ = update(b, ob, data.batch(schedule, step, "R"), "jepa", wb, step)
    state = payload(b, ob, 23, wb, {"best_score": None}, contract, schedule_hash)
    start = time.perf_counter()
    checkpoint(path, state)
    write_seconds = time.perf_counter() - start
    saved = load_checkpoint(path)
    b, ob = initialize(1)
    cursor, wb, _ = restore(saved, b, ob, contract, schedule_hash)
    for step in range(cursor, 26):
        wb, _ = update(b, ob, data.batch(schedule, step, "R"), "jepa", wb, step)
    assert tree_equal(a.state_dict(), b.state_dict())
    assert tree_equal(oa.state_dict(), ob.state_dict()) and wa == wb
    assert tree_equal(
        expected_rng, (torch.get_rng_state(), np.random.get_state(), random.getstate())
    )
    # A corrupt immutable object is rejected by its pointer's checksum before load.
    receipt = read(path / "resume.json")
    file = path / receipt["file"]
    original = file.read_bytes()
    damaged = bytearray(original)
    damaged[len(damaged) // 2] ^= 1
    file.write_bytes(damaged)
    try:
        load_checkpoint(path)
    except AssertionError:
        corruption_rejected = True
    else:
        corruption_rejected = False
    finally:
        file.write_bytes(original)
    assert corruption_rejected
    return {
        "exact_model_teacher_moments_optimizer_rng_resume": True,
        "lambda_after_resume": wa,
        "checkpoint_write_seconds": write_seconds,
        "corruption_rejected_before_torch_load": True,
        "optimizer_updates": 52,
        "interrupted_cursor": 23,
        "final_cursor": 26,
    }


def main():
    setup()
    path = RUN / "preflight" / utc().replace(":", "-")
    path.mkdir(parents=True, exist_ok=False)
    data = TrainingData()
    schedule = load_schedule(141141)
    for i in (0, 7, 51, 110):
        pool = schedule["pool"][i]
        pool = pool[pool >= 0]
        for mode in ("C", "R"):
            batch = data.batch(schedule, i, mode)
            reference = data.view.history(
                int(schedule["issue"][i]), mode, data.data["asset"][pool]
            )
            for key in reference:
                np.testing.assert_array_equal(
                    batch["history"][key].numpy(), reference[key]
                )
    results = {}
    updates = 0
    last_model = None
    try:
        for cell in ("SUP-C", "JEPA-C", "FIXED-C", "SUP-R", "JEPA-R", "FIXED-R"):
            model, optimizer = initialize(141141)
            weight = 0.0
            io = []
            times = []
            records = []
            for step in range(120):
                start = time.perf_counter()
                batch = data.batch(schedule, step, cell[-1])
                io_time = time.perf_counter() - start
                start = time.perf_counter()
                weight, record = update(
                    model,
                    optimizer,
                    batch,
                    kind_of(cell),
                    weight,
                    step,
                    diagnostic=(step in (0, 20, 60, 119)),
                )
                updates += 1
                optimizer_time = time.perf_counter() - start
                if step >= 20:
                    io.append(io_time)
                    times.append(optimizer_time)
                if step in (0, 20, 60, 119):
                    records.append({"step": step + 1, **record})
            probe = teacher_probe(model, data, schedule)
            assert probe["fixed_returns_volume_doubling_max_target_difference"] > 1e-5
            if cell.startswith("JEPA"):
                assert probe["future_log_activity"]["r2_vs_fit_mean"] > 0, (
                    "Future activity not preserved; stop before campaign"
                )
            results[cell] = {
                "warmup": 20,
                "timed_steps": 100,
                "median_optimizer_seconds": float(np.median(times)),
                "mean_optimizer_seconds": float(np.mean(times)),
                "mean_batch_io_seconds": float(np.mean(io)),
                "auxiliary_weight": weight,
                "gradient_and_variance_records": records,
                "teacher_probe": probe,
                "core_activity_projection_data_gradient": "zero; original random columns decay but receive no data gradient"
                if cell.endswith("C")
                else "admitted historical activity trains these columns",
            }
            last_model = model
            save(path / f"{cell}.json", results[cell])
            print(
                {
                    "profile": cell,
                    "median_step_ms": 1000 * np.median(times),
                    "activity_teacher_r2": probe["future_log_activity"][
                        "r2_vs_fit_mean"
                    ],
                },
                flush=True,
            )
        resume = resume_check(data, schedule, path / "resume_fixture")
        updates += resume["optimizer_updates"]
        val = read_samples("broad", "select")
        start = time.perf_counter()
        pred, _ = predict(last_model, data.view, val, "R")
        score = selection_score(pred, val, data.view, data.norm)
        evaluation = time.perf_counter() - start
        assert np.isfinite(score)
        start = time.perf_counter()
        export_and_repair(last_model, data, "FIXED-R", path / "point_export")
        export_seconds = time.perf_counter() - start
        with np.load(path / "point_export/select_outputs.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(
                z["observable"],
                pred * np.asarray(data.norm["target_scale"])
                + data.norm["target_center"],
            )
        cmd = [sys.executable, "-B", "-m", "information_expansion.seal", "--verify"]
        seal = subprocess.run(
            cmd, cwd=PROJECT, text=True, capture_output=True, check=True
        )
        old = json.loads(seal.stdout)
        assert old["status"] == "passed"
        full_steps = len(schedule["issue"])
        step = np.mean(
            [
                v["mean_optimizer_seconds"] + v["mean_batch_io_seconds"]
                for v in results.values()
            ]
        )
        sequential = 30 * (
            full_steps * step
            + 3 * evaluation
            + export_seconds
            + 44 * resume["checkpoint_write_seconds"]
        )
        output = {
            "status": "passed",
            "models": results,
            "resume": resume,
            "disposable_optimizer_updates": updates,
            "candidate_parents": 0,
            "complete_selection_evaluation_seconds": evaluation,
            "complete_four_fold_export_and_eight_head_repair_seconds": export_seconds,
            "steps_per_parent": full_steps,
            "estimated_30_parent_sequential_hours": sequential / 3600,
            "two_worker_wall_speedup": "not assumed; monitor actual running throughput",
            "old_seals": old,
            "cached_and_direct_histories_exact": True,
            "actual_score_writing_replayed": True,
            "unit_optimizer_updates_separate": 1,
            "timing_only_weights_not_candidates": True,
        }
        save(path / "result.json", output)
        save(RUN / "preflight.json", output)
        print(
            {
                "preflight": "passed",
                "updates": updates,
                "sequential_hours": sequential / 3600,
            },
            flush=True,
        )
    finally:
        save(
            path / "optimizer_accounting.json",
            {
                "completed_updates": updates,
                "candidate_fits": 0,
                "unit_test_updates_excluded": True,
            },
        )


if __name__ == "__main__":
    main()
