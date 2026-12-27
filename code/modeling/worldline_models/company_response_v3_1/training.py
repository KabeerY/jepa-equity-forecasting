"""Deterministic bounded fits, isolated teacher warm-up and exact-resume checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..response_v2.schema import digest
from .model import CompanyModel
from .objectives import bank, paired_objective, tensor_batch
from .scenarios import sample
from .teacher import decoder_loss, packet_targets


def source_identity():
    directory = Path(__file__).parent
    return digest(
        {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.glob("*.py"))}
    )


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def host_target(model, labels, reference):
    # Target measurement has no gradients. Eigensolvers run on CPU on every backend.
    units = SimpleNamespace(
        **{
            name: getattr(model, name).detach().cpu()
            for name in (
                "factor_center",
                "factor_scale",
                "return_unit",
                "behavior_center",
                "behavior_scale",
            )
        }
    )
    return packet_targets(units, labels, reference)


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def prepare(data, model, origins, *, count=32, seed=61113031, device="cpu", price_only=False):
    histories = [tensor_batch(data.batch(origins, lead)) for lead in (0, 1)]
    if price_only:
        for history in histories:
            history["facts"][:] = 0
            history["facts_observed"][:] = False
            history["facts_age"][:] = 999
    labels = tensor_batch(data.labels(np.asarray(origins)))
    target = host_target(model, labels, histories[1]["beta"])
    draws = []
    for lead in (0, 1):
        f, residual = sample(data, origins, lead, count=count, seed=seed, device=device)
        if model.arm == "D":
            _, issued_noise = sample(
                data, origins, lead, count=count, seed=seed, device=device, direct=True
            )
            draws.append((f, issued_noise, residual))
        else:
            draws.append((f, residual, residual))
    return (
        [to_device(h, device) for h in histories],
        to_device(labels, device),
        draws,
        to_device(target, device),
    )


@torch.no_grad()
def summary_units(model, data):
    origins = data.stages["fit"][::8]
    labels = tensor_batch(data.labels(origins))
    reference = tensor_batch(data.batch(origins, 1))["beta"]
    target = host_target(model, labels, reference)
    mean, scale, count = [], [], []
    for j in range(5):
        x = target["behavior"][..., j][target["behavior_mask"][..., j]]
        mean.append(float(x.mean()) if len(x) else 0.0)
        scale.append(max(float(x.std(unbiased=False)), 0.1) if len(x) else 1.0)
        count.append(len(x))
    model.behavior_center.copy_(torch.tensor(mean, device=model.return_unit.device))
    model.behavior_scale.copy_(torch.tensor(scale, device=model.return_unit.device))
    return {
        "behavior_mean": mean,
        "behavior_scale": scale,
        "observations": count,
        "fit_only_dates": len(origins),
    }


@torch.no_grad()
def code_units(model, data, device):
    origins = data.stages["fit"][::12]
    labels = tensor_batch(data.labels(origins))
    target = host_target(model, labels, tensor_batch(data.batch(origins, 1))["beta"])
    target = to_device(target, device)
    direction, behavior = model.teacher(target["packet"], target["mask"], target["queries"])
    d = direction[target["supported"]]
    b = behavior[target["behavior_mask"].all(-1)]
    for values, center, scale in (
        (d, model.code_direction_center, model.code_direction_scale),
        (b, model.code_behavior_center, model.code_behavior_scale),
    ):
        if len(values) > 1:
            center.copy_(values.mean(0))
            scale.copy_(values.std(0, unbiased=False).clamp_min(0.1))
    return {
        "direction_coordinates_std": d.std(0, unbiased=False).cpu().tolist(),
        "behavior_coordinates_std": b.std(0, unbiased=False).cpu().tolist(),
    }


@torch.no_grad()
def teacher_readout(model, data, device, *, seed=61111):
    origins = data.stages["fit"][int(0.8 * len(data.stages["fit"])) :][::4]
    labels = tensor_batch(data.labels(origins))
    target = to_device(
        host_target(model, labels, tensor_batch(data.batch(origins, 1))["beta"]), device
    )
    model.eval()

    def error(packet, permutation=False, encoder=None):
        if permutation:
            packet = packet.roll(1, 1)
        encoder = model.teacher if encoder is None else encoder
        d, b = encoder(packet, target["mask"], target["queries"])
        dp, bp = model.direction_decoder(d)[..., 0], model.behavior_decoder(b)
        dm, bm = target["supported"], target["behavior_mask"]
        terms = []
        for j in range(5):
            terms.append(
                float(
                    (bp[..., j][bm[..., j]] - target["behavior"][..., j][bm[..., j]])
                    .square()
                    .mean()
                )
            )
        return {
            "direction_mse": float((dp[dm] - target["slopes"][dm]).square().mean()),
            "behavior_mse": terms,
        }

    actual = error(target["packet"])
    factor_only = target["packet"].clone()
    factor_only[..., 0] = 0
    dm, bm = target["supported"], target["behavior_mask"]
    constant = {
        "direction_mse": float(target["slopes"][dm].square().mean()),
        "behavior_mse": [
            float(target["behavior"][..., j][bm[..., j]].square().mean()) for j in range(5)
        ],
    }
    result = {
        "actual_packet": actual,
        "online_packet": error(target["packet"], encoder=model.packet),
        "factor_only_packet": error(factor_only),
        "wrong_issuer_packet": error(target["packet"], True),
        "constant": constant,
        "fit_audit_dates": len(origins),
        "scope": (
            "last fifth of training dates; excluded from packet warm-up, "
            "not an external financial test"
        ),
    }
    # The candidate must learn at least risk and endpoints from the observed future packet.
    result["passes_initial_decoding"] = bool(
        np.mean(actual["behavior_mse"]) < np.mean(constant["behavior_mse"])
        and np.mean(actual["behavior_mse"]) < np.mean(result["wrong_issuer_packet"]["behavior_mse"])
        and actual["direction_mse"] < constant["direction_mse"]
    )
    model.train()
    return result


def encoder_gradient_norm(loss, model):
    parameters = list(model.stock_tower.parameters()) + list(model.market_tower.parameters())
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return float(
        torch.sqrt(
            sum(
                (g.square().sum() for g in gradients if g is not None),
                start=torch.zeros((), device=loss.device),
            )
        )
    )


def fit(
    data,
    output,
    arm="K",
    seed=61111,
    steps=2000,
    device="cpu",
    draws=32,
    batch_dates=8,
    price_only=False,
    stop_after=None,
    campaign_gate=None,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = CompanyModel(data.stats, arm).to(device)
    history_optimizer = torch.optim.AdamW(model.history_parameters(), lr=0.001, weight_decay=0.01)
    packet_optimizer = torch.optim.AdamW(model.packet_parameters(), lr=0.001, weight_decay=0.01)
    contract = {
        "data_hash": data.version_hash,
        "code_hash": source_identity(),
        "stats": data.stats,
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "draws": draws,
        "batch_dates": batch_dates,
        "device": device,
        "price_only": price_only,
        "teacher_warmup": 200,
        "teacher_initialized_after_packet_warmup": True,
        "history_observable_warmup": 200,
        "auxiliary_budget": 0.1,
        "scenario_mode": "historical",
        "paired_leads": [0, 1],
        "scope": (
            "inspected early historical integration; not current deployment "
            "or independent later confirmation"
        ),
    }
    contract_hash = digest(contract)
    if steps >= 1000:
        gate = Path(campaign_gate) if campaign_gate is not None else None
        receipt = json.loads(gate.read_text()) if gate and gate.exists() else {}
        if not (
            receipt.get("passed")
            and receipt.get("data_hash") == data.version_hash
            and receipt.get("code_hash") == contract["code_hash"]
            and arm in receipt.get("qualified_arms", [])
        ):
            raise ValueError("The full campaign requires a measured integrated preflight gate")
    save_json(output / "contract.json", contract | {"contract_hash": contract_hash})
    snapshot = output / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    for path in Path(__file__).parent.glob("*.py"):
        destination = snapshot / path.name
        if destination.exists() and destination.read_bytes() != path.read_bytes():
            raise ValueError("Frozen run source changed: " + path.name)
        if not destination.exists():
            shutil.copy2(path, destination)
    scales = torch.tensor(data.stats["metric_scale"], dtype=torch.float32, device=device)
    queries = bank(data)
    origins = data.stages["fit"]
    timings, logs, weight = [], [], 0.0
    step_start, warmup_count = 0, 0
    checkpoint = output / "last.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        if saved["contract_hash"] != contract_hash:
            raise ValueError("Checkpoint differs from code/data/experiment contract")
        model.load_state_dict(saved["model"])
        history_optimizer.load_state_dict(saved["history_optimizer"])
        packet_optimizer.load_state_dict(saved["packet_optimizer"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        step_start, warmup_count, weight, timings, logs = (
            saved["step"],
            saved["teacher_warmup"],
            saved["auxiliary_weight"],
            saved["timings"],
            saved["logs"],
        )
    else:
        units = summary_units(model, data)
        save_json(output / "summary_units.json", units)
        warm_origins = origins[: int(0.8 * len(origins))]
        start = time.perf_counter()
        for warm in range(200):
            rng = np.random.default_rng([seed, warm, 61113001])
            chosen = rng.choice(warm_origins, batch_dates, replace=False)
            labels = tensor_batch(data.labels(chosen))
            target = to_device(
                host_target(model, labels, tensor_batch(data.batch(chosen, 1))["beta"]), device
            )
            packet_optimizer.zero_grad(set_to_none=True)
            loss, _ = decoder_loss(model, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.packet_parameters(), 1, error_if_nonfinite=True)
            packet_optimizer.step()
            model.update_teacher()
            warmup_count += 1
        # The future encoder is first trained on fit-only packets; initialize the
        # forecaster's detached EMA target from that warm encoder before code calibration.
        model.teacher.load_state_dict(model.packet.state_dict())
        code = code_units(model, data, device)
        save_json(
            output / "teacher_preflight.json",
            teacher_readout(model, data, device)
            | {"warmup_seconds": time.perf_counter() - start, "code_units": code},
        )
    limit = min(steps, stop_after) if stop_after is not None else steps
    for step in range(step_start, limit):
        start = time.perf_counter()
        rng = np.random.default_rng([seed, step, 61113011])
        chosen = rng.choice(origins, batch_dates, replace=False)
        histories, labels, scenarios, target = prepare(
            data,
            model,
            chosen,
            count=draws,
            seed=seed * 100 + step,
            device=device,
            price_only=price_only,
        )
        history_optimizer.zero_grad(set_to_none=True)
        packet_optimizer.zero_grad(set_to_none=True)
        loss, detail = paired_objective(
            model,
            histories,
            labels,
            scenarios,
            scales,
            queries,
            weight if step >= 200 else 0,
            target,
        )
        if step == 200 and arm in ("FIXED", "EMA", "MULTI"):
            proper_norm = encoder_gradient_norm(detail["proper"], model)
            auxiliary_norm = encoder_gradient_norm(detail["auxiliary"], model)
            weight = min(10.0, 0.1 * proper_norm / max(auxiliary_norm, 1e-10))
            save_json(
                output / "gradient_calibration.json",
                {
                    "step": step,
                    "proper_encoder_norm": proper_norm,
                    "auxiliary_encoder_norm": auxiliary_norm,
                    "weight": weight,
                    "ratio": weight * auxiliary_norm / max(proper_norm, 1e-10),
                    "scope": "fit-only, once after observable warm-up",
                },
            )
            loss = detail["proper"] + weight * detail["auxiliary"]
        decoder, _ = decoder_loss(model, target)
        (loss + decoder).backward()
        torch.nn.utils.clip_grad_norm_(model.history_parameters(), 1, error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(model.packet_parameters(), 1, error_if_nonfinite=True)
        history_optimizer.step()
        packet_optimizer.step()
        model.update_teacher()
        if device == "mps":
            torch.mps.synchronize()
        timings.append(time.perf_counter() - start)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite integrated loss")
        if step % 100 == 0 or step + 1 == limit:
            row = {
                "step": step + 1,
                "proper": float(detail["proper"].detach().cpu()),
                "auxiliary": float(detail["auxiliary"].detach().cpu()),
                "decoder": float(decoder.detach().cpu()),
                "auxiliary_weight": weight,
                "last_step_seconds": timings[-1],
            }
            logs.append(row)
            print(json.dumps({"arm": arm, "seed": seed, **row}), flush=True)
        if (step + 1) % 100 == 0 or step + 1 == limit:
            payload = {
                "model": model.state_dict(),
                "history_optimizer": history_optimizer.state_dict(),
                "packet_optimizer": packet_optimizer.state_dict(),
                "step": step + 1,
                "teacher_warmup": warmup_count,
                "auxiliary_weight": weight,
                "contract_hash": contract_hash,
                "torch_rng": torch.get_rng_state(),
                "timings": timings,
                "logs": logs,
            }
            temporary = output / f"last.{os.getpid()}.tmp"
            torch.save(payload, temporary)
            os.replace(temporary, checkpoint)
    result = {
        "status": "complete" if limit == steps else "smoke_checkpoint",
        "arm": arm,
        "seed": seed,
        "history_updates": limit,
        "packet_updates": warmup_count + limit,
        "teacher_warmup_updates": warmup_count,
        "contract_hash": contract_hash,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "auxiliary_weight": weight,
        "median_step_seconds": float(np.median(timings[20:])),
        "elapsed_optimizer_seconds": float(sum(timings)),
        "teacher": teacher_readout(model, data, device),
        "last_losses": logs[-1],
    }
    save_json(output / "fit_result.json", result)
    return model, result
