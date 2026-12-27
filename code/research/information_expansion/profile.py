"""Disposable real-data optimizer and I/O profile; no candidate campaign or selection."""

from __future__ import annotations

import copy
import json
import time

import numpy as np
import torch

from .common import CONFIG, save
from .controls import read_samples
from .dataset import View
from .model import MatchedModel, future_history, tensor_history


def batches(view, data, steps, *, seed=141141):
    rng = np.random.default_rng(seed)
    rows = {}
    for i, (issue, asset) in enumerate(zip(data["issue"], data["asset"], strict=True)):
        if (
            view.fit[asset]
            and view.canonical[asset]
            and np.isfinite(data["future_returns"][i]).sum() >= 16
        ):
            rows.setdefault(int(issue), []).append(i)
    dates = np.array([t for t, v in rows.items() if len(v) >= 8])
    answer = []
    for _ in range(steps):
        date = int(rng.choice(dates))
        pool = np.asarray(rows[date])
        pool = rng.choice(pool, size=min(32, len(pool)), replace=False)
        assert len(set(view.ciks[data["asset"][pool]])) == len(pool)
        assert (view.split[data["asset"][pool]] == "fit").all()
        answer.append((date, pool))
    return answer


def norm_targets(view, data):
    mask = view.fit[data["asset"]] & view.canonical[data["asset"]]
    center = np.nanmean(data["targets"][mask], 0)
    scale = np.nanstd(data["targets"][mask], 0)
    center = np.where(np.isfinite(center), center, 0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1)
    return center, scale


def make_batch(view, data, sample, mode, center, scale, device):
    issue, rows = sample
    assets = data["asset"][rows]
    h = tensor_history(view.history(issue, mode, assets), device)
    future = future_history(data["future_returns"][rows], view.normalization, device)
    y = (data["targets"][rows] - center) / scale
    mask = np.isfinite(y)
    q = torch.tensor(np.where(mask, y, 0), dtype=torch.float32, device=device)
    groups = torch.arange(len(rows), device=device)
    scored = torch.zeros(len(rows), dtype=torch.bool, device=device)
    scored[:8] = True
    return h, future, q, torch.tensor(mask, device=device), groups, scored


def gradient_norm(loss, parameters):
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return torch.sqrt(sum(g.square().sum() for g in grads if g is not None))


def main():
    torch.set_num_threads(1)
    config = json.loads(CONFIG.read_text())
    view = View("broad")
    view.normalization = json.loads((view.path / "normalization.json").read_text())
    data = read_samples("broad", "fit")
    center, scale = norm_targets(view, data)
    schedule = batches(
        view, data, config["profile_warmup_steps"] + config["profile_timed_steps"]
    )
    io_start = time.perf_counter()
    batch_cache = {
        mode: [
            make_batch(view, data, sample, mode, center, scale, "cpu")
            for sample in schedule
        ]
        for mode in ("C", "R")
    }
    io_seconds = time.perf_counter() - io_start
    torch.manual_seed(141141)
    initial = MatchedModel()
    results = {}
    for label, mode, kind in (
        ("SUP-C", "C", "none"),
        ("JEPA-C", "C", "jepa"),
        ("SUP-R", "R", "none"),
        ("JEPA-R", "R", "jepa"),
        ("FIXED-R", "R", "fixed"),
    ):
        model = copy.deepcopy(initial)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        auxiliary = 0.0
        stats = None
        timings = []
        encoder_initial = [p.detach().clone() for p in model.encoder.parameters()]
        for step, batch in enumerate(batch_cache[mode]):
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            if step == config["profile_warmup_steps"] and kind != "none":
                _, s = model.training_loss(*batch, auxiliary=kind)
                parameters = list(model.encoder.parameters())
                obs = gradient_norm(s["observable_loss"], parameters)
                aux = gradient_norm(s["latent_loss"], parameters)
                if not torch.isfinite(aux) or aux <= 1e-10:
                    raise ValueError("Auxiliary path has no usable encoder gradient")
                auxiliary = float(min(1.0, 0.25 * obs.item() / aux.item()))
            loss, stats = model.training_loss(
                *batch, auxiliary=kind, aux_weight=auxiliary
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite actual profile update")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            model.after_step(stats)
            if step >= config["profile_warmup_steps"]:
                timings.append(time.perf_counter() - start)
        assert all(p.grad is None for p in model.teacher.parameters())
        assert float(stats["teacher_variance"]) > 1e-8
        model.eval()
        start = time.perf_counter()
        with torch.no_grad():
            model.serve(batch_cache[mode][-1][0])
        inference_seconds = time.perf_counter() - start
        displacement = float(
            sum(
                (a - b).square().sum()
                for a, b in zip(
                    model.encoder.parameters(), encoder_initial, strict=True
                )
            ).sqrt()
        )
        results[label] = {
            "device": "cpu",
            "warmup_updates": config["profile_warmup_steps"],
            "timed_updates": len(timings),
            "median_optimizer_seconds": float(np.median(timings)),
            "mean_optimizer_seconds": float(np.mean(timings)),
            "inference_seconds_32_assets": inference_seconds,
            "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "auxiliary_weight_fit_only_calibration": auxiliary,
            "last_fit_observable_loss": float(stats["observable_loss"].detach()),
            "last_fit_teacher_variance": float(stats["teacher_variance"]),
            "encoder_parameter_displacement": displacement,
            "weights": "discarded; timing-only, no trained candidate saved",
            "validation_or_development_scores_read": False,
        }
        print(
            {
                "profile": label,
                "median_step": results[label]["median_optimizer_seconds"],
                "encoder_changed": displacement > 0,
            },
            flush=True,
        )
    total = sum(r["warmup_updates"] + r["timed_updates"] for r in results.values())
    mean_step = np.mean([r["mean_optimizer_seconds"] for r in results.values()])
    save(
        "compute_profile.json",
        {
            "models": results,
            "batch_cache_read_normalize_seconds": io_seconds,
            "profile_neural_updates": total,
            "full_candidate_parents": 0,
            "old_weights_loaded": False,
            "protected_and_heldout_issuers_in_condition_pool": 0,
            "proposed_6_cells_5_seeds_2000_steps_cpu_hours_compute_only": float(
                6 * 5 * 2000 * mean_step / 3600
            ),
            "estimate_excludes_full_validation_checkpoints_io_and_campaign_overheads": True,
            "mps_or_t4_speedup": "unmeasured; no paid GPU required or used",
            "observable_family_weights": {
                "returns": 0.25,
                "risk": 0.25,
                "activity": 0.25,
                "beta_levels": 0.25,
            },
        },
    )


if __name__ == "__main__":
    main()
