"""Discarded numerical/profile work. Never creates a retained parent model."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch

from .common import RUN, save, setup, utc
from .training import (
    fit_dataset,
    make_model,
    model_spec,
    optimizer_for,
    restore_checkpoint,
    save_checkpoint,
    step,
    synchronize,
)

FOLDER = RUN / "F0"


def difference(a, b):
    return max(
        float((a[k].detach().cpu() - b[k].detach().cpu()).abs().max())
        for k in a
        if a[k].numel()
    )


def check_resume(data, rows, device):
    setup(161160)
    spec = model_spec()
    model = make_model(spec, device)
    opt = optimizer_for(model)
    rng = np.random.default_rng(161160)
    step(model, opt, data, rows, "PRIOR_JEPA", 0.1, 100, device)
    path = FOLDER / ("discarded_resume_" + device + ".pt")
    save_checkpoint(
        path,
        model,
        opt,
        epoch=0,
        cursor=1,
        order=[rows, rows],
        rng=rng,
        records=[],
        updates=101,
        spec=spec,
        identity={"discarded": True},
        best={},
    )
    step(model, opt, data, rows, "PRIOR_JEPA", 0.1, 101, device)
    expected = copy.deepcopy(model.state_dict())
    resumed = make_model(spec, device)
    resumed_opt = optimizer_for(resumed)
    receipt = restore_checkpoint(path, resumed, resumed_opt, rng, device)
    assert receipt["cursor"] == 1 and receipt["updates"] == 101
    step(
        resumed, resumed_opt, data, receipt["order"][1], "PRIOR_JEPA", 0.1, 101, device
    )
    error = difference(expected, resumed.state_dict())
    assert error <= (1e-6 if device == "mps" else 0), (device, error)
    path.unlink()
    return {
        "maximum_state_error": error,
        "discarded_updates": 3,
        "optimizer_EMA_moments_cursor_RNG_restored": True,
    }


def parity(data, rows):
    setup(161160)
    cpu = make_model(model_spec(), "cpu")
    mps = copy.deepcopy(cpu).to("mps")
    report = {}
    for device, model in (("cpu", cpu), ("mps", mps)):
        batch = data.batch(rows, device)
        loss, stats = model.loss(batch, data.future(rows, device), "MARKET_JEPA", 0.1)
        loss.backward()
        report[device] = {
            "loss": float(loss.detach().cpu()),
            "location": stats["output"]["location"].detach().cpu(),
            "scale": stats["output"]["scale"].detach().cpu(),
            "gradient": torch.cat(
                [
                    p.grad.detach().cpu().flatten()
                    for p in model.parameters()
                    if p.grad is not None
                ]
            ),
        }
    a, b = report["cpu"], report["mps"]
    grad_relative = float(
        (a["gradient"] - b["gradient"]).norm() / a["gradient"].norm().clamp_min(1e-8)
    )
    loc_error = float((a["location"] - b["location"]).abs().max())
    scale_error = float((a["scale"] - b["scale"]).abs().max())
    assert abs(a["loss"] - b["loss"]) < 2e-4
    assert grad_relative < 0.005 and loc_error < 2e-5 and scale_error < 2e-5
    return {
        "CPU_loss": a["loss"],
        "MPS_loss": b["loss"],
        "gradient_relative_L2": grad_relative,
        "maximum_location_error": loc_error,
        "maximum_scale_error": scale_error,
        "optimizer_updates": 0,
    }


def source_checks(data, ids):
    source = data.source
    assert not np.any(np.char.startswith(source.sessions, "2021"))
    role_sets = {
        role: set(source.ciks[source.roles == role]) for role in np.unique(source.roles)
    }
    for role, ciks in role_sets.items():
        for other, more in role_sets.items():
            assert role == other or not ciks.intersection(more)
    sample = np.random.default_rng(161160).choice(ids, 1000, replace=False)
    t, a = data.data["issue"][sample], data.data["asset"][sample]
    assert np.all(source.segment[t] == source.segment[t - 251])
    replayed = 0
    for j, h in enumerate((1, 5, 20)):
        valid = data.data["target_mask"][sample, j]
        replayed += int(valid.sum())
        good_t, good_a = t[valid], a[valid]
        # Independently recompute from the admitted price panel, not cached y.
        close = source.arrays["close"]
        expected = np.log(close[good_t + h, good_a] / close[good_t, good_a])
        np.testing.assert_allclose(
            expected, data.data["target"][sample[valid], j], rtol=2e-5, atol=2e-7
        )
        assert np.all(source.segment[good_t] == source.segment[good_t + h])
    for fold in ("fit", "select", "calibrate", "development"):
        # Only timing/mask metadata; development numerical outcomes stay closed.
        folder = RUN / "data" / fold
        issues = np.load(folder / "issue.npy", mmap_mode="r")
        masks = np.load(folder / "target_mask.npy", mmap_mode="r")
        limit = {
            "fit": "2018-12-31",
            "select": "2019-12-31",
            "calibrate": "2020-12-31",
            "development": "2026-08-27",
        }[fold]
        for j, h in enumerate((1, 5, 20)):
            assert np.all(source.sessions[issues[masks[:, j]] + h] <= limit)
    return {
        "independent_close_replays": replayed,
        "sample_rows": 1000,
        "issuer_roles_disjoint": True,
        "reserved_year_absent": True,
        "horizon_maturity_and_gap_guards": True,
        "development_outcomes_scored": False,
    }


def profile(data, ids, device, backbone="attention", timed=100, warm=20):
    setup(161160)
    model = make_model(model_spec(backbone=backbone), device)
    opt = optimizer_for(model)
    rng = np.random.default_rng(161160)
    load_times, elapsed = [], []
    for i in range(warm + timed):
        rows = rng.choice(ids, 256, replace=False)
        start = time.perf_counter()
        # Real on-device batch construction and training step, no data proxy.
        step(model, opt, data, rows, "SUP", 0, 100 + i, device)
        synchronize(device)
        duration = time.perf_counter() - start
        if i >= warm:
            elapsed.append(duration)
    for _ in range(20):
        rows = rng.choice(ids, 256, replace=False)
        start = time.perf_counter()
        data.batch(rows, device)
        synchronize(device)
        load_times.append(time.perf_counter() - start)
    ms = float(np.median(elapsed) * 1000)
    return {
        "device": device,
        "backbone": backbone,
        "batch": 256,
        "warm_updates": warm,
        "timed_updates": timed,
        "discarded_updates": warm + timed,
        "median_step_ms": ms,
        "p90_step_ms": float(np.quantile(elapsed, 0.9) * 1000),
        "median_batch_build_ms": float(np.median(load_times) * 1000),
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "12_pass_parent_hours": ms / 1000 * np.ceil(len(ids) / 256) * 12 / 3600,
        "MPS_allocated_bytes": torch.mps.current_allocated_memory()
        if device == "mps"
        else None,
    }


def calibrate(data, ids, device):
    """One disposable SUP prefix, then the same 100 fit batches per target."""
    setup(161160)
    model = make_model(model_spec(), device)
    opt = optimizer_for(model)
    rng = np.random.default_rng(161160)
    warm = [rng.choice(ids, 256, replace=False) for _ in range(100)]
    batches = [rng.choice(ids, 256, replace=False) for _ in range(100)]
    for i, rows in enumerate(warm):
        step(model, opt, data, rows, "SUP", 0, i, device)
    # This disposable prefix is discarded. Every retained parent starts afresh.
    params = tuple(model.encoder.parameters())
    norms = {name: [] for name in ("FIXED", "MARKET_JEPA", "PRIOR_JEPA")}
    observed = []
    for rows in batches:
        batch, future = data.batch(rows, device), data.future(rows, device)
        for name in norms:
            _, stats = model.loss(batch, future, name, 1)
            obs_grad = torch.autograd.grad(
                stats["observable"], params, retain_graph=True
            )
            aux_grad = torch.autograd.grad(
                stats["auxiliary"], params, allow_unused=True
            )
            obs_norm = torch.stack([g.square().sum() for g in obs_grad]).sum().sqrt()
            aux_norm = (
                torch.stack([g.square().sum() for g in aux_grad if g is not None])
                .sum()
                .sqrt()
            )
            norms[name].append(float(aux_norm.detach().cpu()))
            if name == "FIXED":
                observed.append(float(obs_norm.detach().cpu()))
    records = {}
    for name, values in norms.items():
        ratios = 0.1 * np.asarray(observed) / np.maximum(values, 1e-12)
        value = float(np.clip(np.median(ratios), 0.001, 1))
        records[name] = {
            "coefficient": value,
            "median_raw_coefficient": float(np.median(ratios)),
            "median_observable_gradient_norm": float(np.median(observed)),
            "median_auxiliary_gradient_norm": float(np.median(values)),
            "achieved_median_ratio": float(
                np.median(value * np.asarray(values) / np.maximum(observed, 1e-12))
            ),
        }
    return {
        "view": data.view,
        "specification": model.spec,
        "fit_batches": 100,
        "discarded_updates": 100,
        "gradient_only_batches": 300,
        "seed": 161160,
        "selection_or_development_used": False,
        "objectives": records,
    }


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    assert not (FOLDER / "PASS.json").exists()
    setup(161160)
    data, ids = fit_dataset("X")
    rows = np.random.default_rng(161160).choice(ids, 64, replace=False)
    result = {"started": utc(), "prior_discarded_smoke_updates": 4}

    def record(key, value):
        result[key] = value
        save(FOLDER / "progress.json", result)
        print({"F0": key, "result": value}, flush=True)

    record("source_checks", source_checks(data, ids))
    record("CPU_resume", check_resume(data, rows, "cpu"))
    assert torch.backends.mps.is_available(), (
        "Local MPS unavailable; review compute before fits"
    )
    record("CPU_MPS_parity", parity(data, rows))
    record("MPS_resume", check_resume(data, rows, "mps"))
    for device in ("cpu", "mps"):
        record(device + "_profile", profile(data, ids, device))
    for backbone in ("gru", "tcn"):
        try:
            record(
                backbone + "_probe",
                profile(data, ids, "mps", backbone, timed=3, warm=2),
            )
        except (NotImplementedError, RuntimeError) as exc:
            record(
                backbone + "_probe",
                {
                    "qualified_device": "cpu",
                    "MPS_error": str(exc),
                    "failed_probe_attempts": 1,
                },
            )
    record("gradient_calibration_X", calibrate(data, ids, "mps"))
    # Freeze a separate coefficient set for the masked view on the same fit rows.
    data.view = "R"
    record("gradient_calibration_R", calibrate(data, ids, "mps"))
    result["finished"] = utc()
    result["status"] = "PASS"
    result["parents_created"] = 0
    save(FOLDER / "PASS.json", result)
    print({"F0": "PASS", "parents_created": 0}, flush=True)


if __name__ == "__main__":
    main()
