from __future__ import annotations

import copy
import platform
import resource
import time
from pathlib import Path

import numpy as np
import torch

from worldline_models.revision.data import load_data, write_json

from .inputs import TemporalInputs
from .network import TemporalModel, make_teacher, training_loss, update_teacher
from .training import code_hash, seed_all, sync


def profile(config: dict, dataset: Path, output: Path, iterations: int = 8) -> dict:
    data = load_data(dataset)
    results = []
    seed_all(config["seeds"][0], config["cpu_threads"])
    cpu = TemporalModel(config)
    base_weights = copy.deepcopy(cpu.state_dict())
    predictions, gradients = {}, {}
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    if torch.cuda.is_available():
        devices.append("cuda")
    for device in devices:
        started = time.monotonic()
        try:
            bank = TemporalInputs(data, config, device)
            model = TemporalModel(config).to(device)
            model.load_state_dict(base_weights)
            teacher = make_teacher(model)
            batch = bank.batch(bank.fit_ids[: config["batch_size"]], future=True)
            # First forward/backward at identical weights compares both outputs and gradients.
            initial = model(batch)
            loss, _ = training_loss(model, teacher, batch, "D", config)
            loss.backward()
            predictions[device] = initial["initial_sigma"].detach().cpu().numpy()
            gradients[device] = (
                torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
                .detach()
                .cpu()
                .numpy()
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
            times = []
            for iteration in range(iterations + 2):
                sync(device)
                before = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                loss, _ = training_loss(model, teacher, batch, "D", config)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config["gradient_clip"], error_if_nonfinite=True
                )
                optimizer.step()
                update_teacher(teacher, model, config["ema_decay"])
                sync(device)
                if iteration >= 2:
                    times.append(time.monotonic() - before)
            if not np.isfinite(float(loss.detach().cpu())):
                raise FloatingPointError("Nonfinite profiled loss")
            relative_gradient_error = float(
                np.linalg.norm(gradients[device] - gradients["cpu"])
                / max(np.linalg.norm(gradients["cpu"]), 1e-8)
            )
            results.append(
                {
                    "device": device,
                    "status": "ok",
                    "step_seconds_median": float(np.median(times)),
                    "gradient_relative_l2_vs_cpu": relative_gradient_error,
                    "sigma_max_absolute_vs_cpu": float(
                        np.max(np.abs(predictions[device] - predictions["cpu"]))
                    ),
                    "loss_finite": True,
                    "steps_per_epoch": int(np.ceil(len(bank.fit_ids) / config["batch_size"])),
                    "measured_seconds": time.monotonic() - started,
                    "mps_allocated_bytes": int(torch.mps.driver_allocated_memory())
                    if device == "mps"
                    else None,
                }
            )
        except (RuntimeError, NotImplementedError, FloatingPointError) as error:
            results.append(
                {
                    "device": device,
                    "status": "failed",
                    "error": str(error)[:1800],
                    "measured_seconds": time.monotonic() - started,
                }
            )
    eligible = [
        r for r in results if r["status"] == "ok" and r["gradient_relative_l2_vs_cpu"] < 1e-3
    ]
    recommended = min(eligible, key=lambda r: r["step_seconds_median"])["device"]
    result = {
        "config": config,
        "code_sha256": code_hash(),
        "profiles": results,
        "recommended_device": recommended,
        "torch": torch.__version__,
        "max_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "rss_units": "bytes" if platform.system() == "Darwin" else "KiB",
        "scope": "correctness and throughput on training inputs; no candidate score selection",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    return result
