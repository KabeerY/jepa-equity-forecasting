"""Precompute the registered M6 cases on spare CPUs while scoring continues.

The original M6 runner still fixes thresholds and aggregates qualifications.
This helper publishes its existing per-case JSON format, without changing any
seed, method, support rule, threshold, or claim gate.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import numpy as np
import torch

from worldline_final import change
from worldline_final.campaign import verify_freeze
from worldline_final.common import PROJECT, RUN, read, save, setup, sha, utc
from worldline_final.evaluation import representative
from worldline_final.model import ForecastModel

STAGE = PROJECT / "artifacts/research/worldline_final_acceleration_2026-11-17_v1"
MODELS = None


@contextmanager
def reuse_codes(model):
    """Reuse only the immediate duplicate codes(batch) call in neural_profiles."""
    assert not model.training
    original = model.codes
    pending = None

    def codes(batch):
        nonlocal pending
        if pending is not None and pending[0] is batch:
            value = pending[1]
            pending = None
            return value
        value = original(batch)
        pending = (batch, value)
        return value

    model.codes = codes
    try:
        yield
    finally:
        model.codes = original


def descriptors():
    f5 = read(RUN / "stages/F5.json")
    chosen = read(RUN / "selections/JEPA_validation.json")["objective"]
    result = {}
    for arm in ("SUP", "FIXED", chosen):
        parent = representative(
            [p for p in f5["parents"] if p["identity"]["objective"] == arm],
            "response_score",
        )
        checkpoint = RUN / "stage_checkpoints/F5" / parent["name"] / "best_response.pt"
        result[arm] = {"checkpoint": str(checkpoint), "sha256": sha(checkpoint),
                       "view": parent["identity"]["view"]}
    return result


def load_models():
    setup(171180)
    result = {}
    for arm, item in descriptors().items():
        payload = torch.load(item["checkpoint"], map_location="cpu", weights_only=False)
        model = ForecastModel(payload["spec"]).eval()
        model.load_state_dict(payload["state_dict"], strict=True)
        result[arm] = (model, item["view"])
    return result


def initialize():
    global MODELS
    MODELS = load_models()


def measures(seed, world, models, *, reuse=True):
    synthetic = change.inputs(change.simulate(seed, world))
    values = {name: change.statistics(change.statistical_profiles(synthetic, name), synthetic)
              for name in ("rolling", "discounted", "shrunk")}
    values["bayesian_change_point"] = change.bayesian_statistics(synthetic)
    for name, (model, view) in models.items():
        if reuse:
            with reuse_codes(model):
                profile = change.neural_profiles(model, synthetic, view, "cpu")
        else:
            profile = change.neural_profiles(model, synthetic, view, "cpu")
        values[name] = change.statistics(profile, synthetic)
    return synthetic, values


def calibration_record(values):
    return {name: [float(np.max(m["score"][m["allowed"][:, j]
                     & np.isfinite(m["score"][:, j]), j]))
                   if (m["allowed"][:, j] & np.isfinite(m["score"][:, j])).any()
                   else 0.0 for j in range(2)] for name, m in values.items()}


def test_record(values, thresholds, onset, world):
    result = {}
    for name, m in values.items():
        emitted = change.alerts(m, np.asarray(thresholds[name]))
        channel = 1 if world == "issuer_residual_scale" else 0
        expected = change.alerts(m, np.asarray(thresholds[name]), channel)
        window = expected[(expected >= onset) & (expected <= onset + 90)]
        result[name] = {
            "annual_any_alert": bool(len(emitted)),
            "detected_within_90": bool(len(window)),
            "delay": int(window[0] - onset) if len(window) else None,
            "mean_support_fraction": float(m["allowed"][:, 0].mean()),
            "risk_support_fraction": float(m["allowed"][:, 1].mean()),
            "onset_supplied_to_detector": False,
        }
    return result


def jobs(phase):
    worlds = change.NULL_WORLDS if phase == "calibration" else change.NULL_WORLDS + change.CHANGE_WORLDS
    repetitions, base = (64, 162000) if phase == "calibration" else (128, 182000)
    return [{"phase": phase, "world": world, "repetition": repetition,
             "seed": base + 1000 * index + repetition,
             "relative": f"{phase}/{world}_{repetition}.json"}
            for index, world in enumerate(worlds) for repetition in range(repetitions)]


def execute(job):
    started = time.monotonic()
    destination = STAGE / "cases" / job["relative"]
    if not destination.exists():
        synthetic, values = measures(job["seed"], job["world"], MODELS)
        if job["phase"] == "calibration":
            record = calibration_record(values)
        else:
            thresholds = read(STAGE / "thresholds.json")["thresholds"]
            # The onset is available only to the original scoring procedure.
            onset = change.simulate(job["seed"], job["world"])["onset"]
            record = test_record(values, thresholds, onset, job["world"])
        save(destination, record)
    return {"relative": job["relative"], "sha256": sha(destination),
            "seconds": time.monotonic() - started, "pid": os.getpid()}


def verify_sources():
    verify_freeze()
    for relative, digest in read(RUN / "evaluation_freeze.json")["files"].items():
        assert sha(PROJECT / relative) == digest, relative
    freeze = read(RUN / "acceleration_freeze.json")
    assert sha(Path(__file__)) == freeze["executor_sha256"]
    assert descriptors() == freeze["models"]


@contextmanager
def exclusive_parent(pid):
    command = subprocess.check_output(["ps", "-p", str(pid), "-o", "command="], text=True)
    assert "worldline_cloud.controller --through F6" in command
    assert not (RUN / "PHASE1_MANIFEST.json").exists(), "Never modify a sealed run"
    os.kill(pid, signal.SIGSTOP)
    try:
        assert not (RUN / "PHASE1_MANIFEST.json").exists(), "Run sealed before the suspension took effect"
        assert not (RUN / "PHASE1_SELECTION_RECORD.json").exists(), "Evaluation already reached its final record"
        verify_sources()
        yield
    finally:
        os.kill(pid, signal.SIGCONT)


def publish(phase, parent_pid):
    assigned = jobs(phase)
    with exclusive_parent(parent_pid):
        folder = RUN / "M6"
        if phase == "calibration":
            assert not list((folder / "calibration").glob("*.json")), "M6 calibration already started"
            assert not (folder / "thresholds.json").exists()
            omitted = None
        else:
            for job in jobs("calibration"):
                assert sha(folder / job["relative"]) == sha(STAGE / "cases" / job["relative"])
            if (folder / "thresholds.json").exists():
                assert read(folder / "thresholds.json")["thresholds"] == read(STAGE / "thresholds.json")["thresholds"]
            # Preserve a possibly in-flight original MPS case; never overwrite it.
            omitted = next((j["relative"] for j in assigned if not (folder / j["relative"]).exists()), None)
        imported, preserved = {}, []
        for job in assigned:
            relative = job["relative"]
            target = folder / relative
            if target.exists() or relative == omitted:
                preserved.append(relative)
                continue
            source = STAGE / "cases" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".import.tmp")
            shutil.copyfile(source, temporary)
            assert sha(temporary) == sha(source)
            temporary.replace(target)
            imported[relative] = sha(target)
        save(RUN / f"acceleration_{phase}_import.json", {
            "at": utc(), "device": "CPU float32 neural inference; original float64 statistics",
            "executor_sha256": sha(Path(__file__)), "qualification": read(STAGE / "QUALIFICATION.json"),
            "imported": imported, "preserved_original_cases": preserved,
            "in_flight_original_case_preserved": omitted,
            "original_M6_aggregator_and_threshold_rule": "unchanged",
        })
    return {"imported": len(imported), "preserved": len(preserved), "original_in_flight": omitted}


def qualify(parent_pid):
    verify_sources()
    models = load_models()
    report = {"at": utc(), "status": "pass", "registered_cases_written": 0,
              "executor_sha256": sha(Path(__file__)),
              "CPU_reuse": [], "CPU_MPS": [], "models": descriptors()}
    for index, world in enumerate(("stable", "issuer_slope", "issuer_residual_scale", "missingness")):
        synthetic = change.inputs(change.simulate(171180 + index, world))
        for arm, (model, view) in models.items():
            reference = change.neural_profiles(model, synthetic, view, "cpu")
            with reuse_codes(model):
                fast = change.neural_profiles(model, synthetic, view, "cpu")
            assert all(np.array_equal(reference[k], fast[k], equal_nan=True)
                       for k in ("times", "beta", "residual", "surprise"))
            a, b = change.statistics(reference, synthetic), change.statistics(fast, synthetic)
            assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)
            report["CPU_reuse"].append({"objective": arm, "world": world, "bit_exact": True})
    synthetic = change.inputs(change.simulate(171188, "nonlinear_environment"))
    cpu = {arm: change.neural_profiles(model, synthetic, view, "cpu")
           for arm, (model, view) in models.items()}
    with exclusive_parent(parent_pid):
        for arm, (model, view) in models.items():
            model.to("mps")
            other = change.neural_profiles(model, synthetic, view, "mps")
            for key in ("beta", "residual", "surprise"):
                np.testing.assert_allclose(cpu[arm][key], other[key], rtol=2e-5, atol=2e-6, equal_nan=True)
            left, right = change.statistics(cpu[arm], synthetic), change.statistics(other, synthetic)
            np.testing.assert_array_equal(left["allowed"], right["allowed"])
            np.testing.assert_allclose(left["score"], right["score"], rtol=5e-5, atol=5e-6, equal_nan=True)
            model.to("cpu")
            report["CPU_MPS"].append({"objective": arm, "world": "nonlinear_environment", "pass": True})
    # Check the exported case schema and gate calculations against the frozen
    # original runner, using cheap deterministic measures and a separate folder.
    # Actual encoder numerical equality is tested above on complete profiles.
    original = change.RUN
    shadow = STAGE / "aggregation_reference"
    shadow.mkdir(exist_ok=True)
    save(shadow / "normalization.json", read(RUN / "normalization.json"))
    save(shadow / "target_normalization.json", read(RUN / "target_normalization.json"))
    old = (change.inputs, change.statistical_profiles, change.bayesian_statistics, change.neural_profiles)
    methods = ("rolling", "discounted", "shrunk", "bayesian_change_point", *models)
    fixtures = {}
    def fake_inputs(simulation):
        return simulation
    def fake_profiles(synthetic, method, *args, **kwargs):
        # Return enough supported dates for persistence and both scoring channels.
        times = np.arange(593, 845)
        rng = np.random.default_rng(synthetic["seed"])
        score = rng.random((len(times), 2)) * .1
        if synthetic["world"] in change.CHANGE_WORLDS:
            score[times >= synthetic["onset"]] += .5
        return {"times": times, "score": score, "allowed": np.ones_like(score, bool)}
    old_statistics = change.statistics
    try:
        change.RUN = shadow
        change.inputs = fake_inputs
        change.statistics = lambda profile, synthetic: profile
        change.statistical_profiles = fake_profiles
        change.bayesian_statistics = lambda synthetic: fake_profiles(synthetic, "bayesian_change_point")
        change.neural_profiles = lambda model, synthetic, view, device: fake_profiles(synthetic, "neural")
        change.run({arm: {"model": model, "view": view, "device": "cpu"}
                    for arm, (model, view) in models.items()}, calibration_repetitions=1, test_repetitions=1)
        thresholds = read(shadow / "M6/thresholds.json")["thresholds"]
        for index, world in enumerate(change.NULL_WORLDS):
            synthetic = change.simulate(162000 + 1000 * index, world)
            values = {name: fake_profiles(synthetic, name) for name in methods}
            assert calibration_record(values) == read(shadow / "M6/calibration" / f"{world}_0.json")
        for index, world in enumerate(change.NULL_WORLDS + change.CHANGE_WORLDS):
            synthetic = change.simulate(182000 + 1000 * index, world)
            values = {name: fake_profiles(synthetic, name) for name in methods}
            assert test_record(values, thresholds, synthetic["onset"], world) == read(shadow / "M6/test" / f"{world}_0.json")
    finally:
        change.RUN = original
        change.inputs, change.statistical_profiles, change.bayesian_statistics, change.neural_profiles = old
        change.statistics = old_statistics
    report["original_aggregation_schema_cases"] = 19
    save(STAGE / "QUALIFICATION.json", report)
    print({"qualification": "pass", "exact_CPU_profiles": len(report["CPU_reuse"]), "original_schema_cases": 19}, flush=True)


def run(parent_pid, workers):
    verify_sources()
    assert read(STAGE / "QUALIFICATION.json")["status"] == "pass"
    assert read(STAGE / "QUALIFICATION.json")["executor_sha256"] == sha(Path(__file__))
    assert workers == 2, "This measured plan uses two spare CPU processes"
    completed = []
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=initialize) as pool:
        for phase in ("calibration", "test"):
            pending = {pool.submit(execute, job): job for job in jobs(phase)}
            for future in as_completed(pending, timeout=4 * 3600):
                result = future.result()
                completed.append(result)
                save(STAGE / "progress.json", {"at": utc(), "phase": phase, "completed": len(completed),
                     "total": 1920, "workers": workers, "parent_evaluator": parent_pid,
                     "seconds": time.monotonic() - started, "last": result, "status": "running"})
                if len(completed) % 32 == 0:
                    print({"M6_parallel_completed": len(completed), "total": 1920,
                           "seconds": round(time.monotonic() - started, 1)}, flush=True)
            if phase == "calibration":
                values = {}
                for job in jobs(phase):
                    for name, value in read(STAGE / "cases" / job["relative"]).items():
                        values.setdefault(name, []).append(value)
                thresholds = {name: np.maximum(np.quantile(records, .975, axis=0), [.01, .01])
                              for name, records in values.items()}
                save(STAGE / "thresholds.json", {"thresholds": thresholds, "calibration_cases": 512,
                     "test_outcomes_used": False, "rule": "original frozen 97.5th percentile"})
            receipt = publish(phase, parent_pid)
            save(STAGE / f"{phase}_publication.json", {"at": utc(), **receipt})
    save(STAGE / "COMPLETE.json", {"at": utc(), "registered_cases": len(completed),
         "seconds": time.monotonic() - started, "workers_finished": True,
         "records": completed, "original_aggregation": "running in canonical evaluator"})
    save(STAGE / "progress.json", {"at": utc(), "status": "complete", "completed": len(completed), "total": 1920,
         "seconds": time.monotonic() - started, "workers_finished": True})


def supervised(command, parent_pid=None, timeout_seconds=4 * 3600):
    """A separate process group makes the wall-clock guard cover pool children."""
    process = subprocess.Popen(command, start_new_session=True)
    try:
        code = process.wait(timeout=timeout_seconds)
        if code:
            raise subprocess.CalledProcessError(code, command)
    except BaseException:
        if parent_pid is not None:
            try:
                current = subprocess.check_output(["ps", "-p", str(parent_pid), "-o", "command="], text=True)
                if "worldline_cloud.controller --through F6" in current:
                    os.kill(parent_pid, signal.SIGCONT)
            except (ProcessLookupError, subprocess.CalledProcessError):
                pass
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        except ProcessLookupError:
            pass
        raise


def main():
    import sys
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qualify", action="store_true")
    p.add_argument("--supervise", action="store_true")
    p.add_argument("--parent-pid", type=int, required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.supervise:
        def terminate(_signal, _frame):
            raise InterruptedError("Acceleration supervisor stopped")
        signal.signal(signal.SIGTERM, terminate)
        supervised([sys.executable, "-B", "-m", "worldline_acceleration.change_parallel",
                    "--parent-pid", str(args.parent_pid), "--workers", str(args.workers)], args.parent_pid)
    elif args.qualify:
        qualify(args.parent_pid)
    else:
        run(args.parent_pid, args.workers)


if __name__ == "__main__":
    main()
