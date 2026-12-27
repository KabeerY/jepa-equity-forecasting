"""Integrated data, backend, resume and teacher gates before any full campaign."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from worldline_models.runtime_resources import peak_rss_bytes

from ..company_features_v3 import at_issue
from .forecast import issue
from .model import CompanyModel
from .objectives import bank, paired_objective
from .teacher import decoder_loss
from .training import fit, prepare, save_json, source_identity


def profile(data, output, device):
    torch.set_num_threads(1)
    torch.manual_seed(61113101)
    model = CompanyModel(data.stats, "EMA").to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.001)
    scales = torch.tensor(data.stats["metric_scale"], device=device, dtype=torch.float32)
    timings, initial_grad = [], None
    start = time.perf_counter()
    for step in range(120):
        rng = np.random.default_rng([61113103, step])
        dates = rng.choice(data.stages["fit"], 8, replace=False)
        h, labels, draws, target = prepare(data, model, dates, device=device, seed=61113107 + step)
        if device == "mps":
            torch.mps.synchronize()
        tick = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss, _ = paired_objective(model, h, labels, draws, scales, bank(data), 0.03, target)
        decoder, _ = decoder_loss(model, target)
        (loss + decoder).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        if step == 0:
            initial_grad = torch.cat(
                [p.grad.detach().cpu().flatten() for p in model.parameters() if p.grad is not None]
            ).numpy()
        opt.step()
        model.update_teacher()
        if device == "mps":
            torch.mps.synchronize()
        timings.append(time.perf_counter() - tick)
        if not torch.isfinite(loss):
            raise ValueError("Backend generated a nonfinite loss")
    total = time.perf_counter() - start
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "profile.pt"
        tick = time.perf_counter()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, checkpoint)
        save = time.perf_counter() - tick
        tick = time.perf_counter()
        torch.load(checkpoint, map_location=device, weights_only=False)
        load = time.perf_counter() - tick
        size = checkpoint.stat().st_size
    if device == "mps":
        model = model.cpu()
    tick = time.perf_counter()
    prediction = issue(data, model, int(data.stages["select"][0]), count=256)
    evaluation = time.perf_counter() - tick
    result = {
        "device": device,
        "names": len(data.asset_ids),
        "dates_per_batch": 8,
        "timed_steps": 100,
        "median_optimizer_seconds": float(np.median(timings[20:])),
        "p90_optimizer_seconds": float(np.quantile(timings[20:], 0.9)),
        "total_including_inputs_120_steps_seconds": total,
        "mean_full_step_seconds": total / 120,
        "evaluation_256_single_date_seconds": evaluation,
        "checkpoint_save_seconds": save,
        "checkpoint_load_seconds": load,
        "checkpoint_bytes": size,
        "process_max_rss_bytes": peak_rss_bytes(),
        "last_loss": float(loss.detach().cpu()),
        "finite_forecast": bool(np.isfinite(prediction["terminal"]).all()),
        "scope": "disposable integrated timing run; no selected forecasting checkpoint",
    }
    save_json(output, result)
    return result, initial_grad


def data_audit(data):
    checks = {}
    for t in (
        int(data.stages["fit"][0]),
        int(data.stages["select"][0]),
        int(data.stages["score"][-1]),
    ):
        reference = at_issue(data.raw, t)
        for key in ("stock", "stock_observed", "market", "market_observed"):
            np.testing.assert_array_equal(data.arrays[key][t], getattr(reference, key))
    checks["core_reference_replays"] = 3
    checks["reserved_2021_absent"] = all(not s.startswith("2021") for s in data.sessions)
    counts = {}
    import pandas as pd

    for stage, dates in data.stages.items():
        labels = data.labels(dates)
        end = data.protocol["fit_through"] if stage == "fit" else data.protocol[stage][1]
        session = data.clock.calendar.date_to_session(pd.Timestamp(end), direction="previous")
        cutoff = pd.Timestamp(data.clock.issue(session.strftime("%Y-%m-%d"))).value
        assert (labels["available_at"][labels["horizon_valid"]] <= cutoff).all()
        assert not labels["horizon_valid"][:, ~data.fit_assets].any()
        counts[stage] = {
            "dates": len(dates),
            "training_issuer_horizon_outcomes": int(labels["horizon_valid"].sum()),
            "horizon_outcomes": labels["horizon_valid"].sum((0, 1)).tolist(),
            "endpoint_without_full_path": int(
                (labels["horizon_valid"] & ~labels["daily_valid"].all(-1)[..., None]).sum()
            ),
        }
    checks["stages"] = counts
    # Block the outcome API entirely while issuing an ordinary historical prediction.
    model = CompanyModel(data.stats).eval()
    origin = int(data.stages["score"][0])
    before = issue(data, model, origin, count=32)["terminal"]
    original = data.targets

    def forbidden(*args, **kwargs):
        raise AssertionError("Serving touched the outcome store")

    data.targets = forbidden
    after = issue(data, model, origin, count=32)["terminal"]
    data.targets = original
    np.testing.assert_array_equal(before, after)
    checks["serving_outcome_api_blocked_and_identical"] = True
    checks["facts_same_clock_conflicts_masked"] = data.factbook.same_clock_conflicts
    return checks


def exact_resume(data, output):
    output = Path(output)
    full, _ = fit(data, output / "uninterrupted", "EMA", steps=240)
    fit(data, output / "resumed", "EMA", steps=240, stop_after=220)
    resumed, _ = fit(data, output / "resumed", "EMA", steps=240)
    equal = all(torch.equal(v, resumed.state_dict()[k]) for k, v in full.state_dict().items())
    assert equal, "Exact resume altered model state"
    a = torch.load(output / "uninterrupted" / "last.pt", weights_only=False)
    b = torch.load(output / "resumed" / "last.pt", weights_only=False)
    for name in ("history_optimizer", "packet_optimizer"):
        for key, state in a[name]["state"].items():
            for field, value in state.items():
                if torch.is_tensor(value):
                    assert torch.equal(value, b[name]["state"][key][field])
    return {
        "passed": equal,
        "distinct_completed_parents": 2,
        "history_updates": 480,
        "teacher_warmup_updates": 400,
        "optimizer_states_identical": True,
        "scope": "same-device CPU exact resume; no cross-device equality promise",
    }


def run(data, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    audit = data_audit(data)
    save_json(directory / "data_audit.json", audit)
    cpu, cg = profile(data, directory / "profile_cpu.json", "cpu")
    mps = None
    if torch.backends.mps.is_available():
        try:
            mps, mg = profile(data, directory / "profile_mps.json", "mps")
            mps["initial_gradient_relative_l2_vs_cpu"] = float(
                np.linalg.norm(mg - cg) / np.linalg.norm(cg)
            )
            save_json(directory / "profile_mps.json", mps)
        except (RuntimeError, NotImplementedError) as error:
            mps = {"qualified": False, "error": str(error)}
            save_json(directory / "profile_mps.json", mps)
    resume = exact_resume(data, directory / "resume")
    save_json(directory / "resume.json", resume)
    smoke = {}
    for arm in ("D", "K", "FIXED", "EMA", "MULTI"):
        _, result = fit(data, directory / "smoke" / arm, arm, steps=500)
        smoke[arm] = result
    learned_ok = smoke["EMA"]["teacher"]["passes_initial_decoding"]
    qualified = ["D", "K", "FIXED", "MULTI"] + (["EMA"] if learned_ok else [])
    gate = {
        "passed": bool(cpu["finite_forecast"] and resume["passed"]),
        "data_hash": data.version_hash,
        "code_hash": source_identity(),
        "qualified_arms": qualified,
        "learned_target_decoding_passed": learned_ok,
        "selected_device": "cpu",
        "backend_rule": "CPU has exact-resume qualification; MPS is a throughput diagnostic",
        "training_scope": "32-security historical integration only; 503-name scaling unmeasured",
        "smoke_checkpoint_hashes": {a: r["checkpoint_sha256"] for a, r in smoke.items()},
        "criterion": (
            "finite data/losses, exact CPU resume, supported teacher decoding; "
            "no financial-skill gate inferred"
        ),
        "device_projection_25_fits_seconds": 25 * 2000 * cpu["mean_full_step_seconds"],
    }
    save_json(directory.parent / "campaign_gate.json", gate)
    return gate
