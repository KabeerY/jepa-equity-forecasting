"""Matched direct, fixed-target and forward-JEPA stock-only forecasting models."""

from __future__ import annotations

import copy
import io
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .artifacts import write_bytes, write_json
from .schema import digest
from .state import PatchTower
from .training import source_hash, torch_crps

ARMS = ("DIRECT", "FIXED", "JEPA")


class StockModel(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown stock-only arm")
        self.arm = arm
        self.encoder = PatchTower()
        self.representation = nn.Sequential(nn.Linear(64, 16), nn.LayerNorm(16))
        self.head = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 6))
        self.predictor = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 16))
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.target_representation = copy.deepcopy(self.representation).requires_grad_(False)

    def encode(self, history):
        return self.representation(self.encoder(*history))

    def parameters_at_issue(self, history):
        state = self.encode(history)
        output = self.head(state).reshape(-1, 3, 2)
        return output[..., 0], F.softplus(output[..., 1]) + 0.05, state

    @torch.no_grad()
    def future_target(self, packet, unit):
        b = len(packet)
        values = torch.zeros(b, 126, 12)
        mask = torch.zeros_like(values, dtype=torch.bool)
        values[:, -20:, 0] = (packet / unit).clamp(-10, 10)
        mask[:, -20:, 0] = True
        return self.target_representation(
            self.target_encoder(values, mask, torch.zeros_like(values))
        )

    @torch.no_grad()
    def update_target(self, momentum=0.99):
        for target, online in (
            (self.target_encoder, self.encoder),
            (self.target_representation, self.representation),
        ):
            for old, new in zip(target.parameters(), online.parameters(), strict=True):
                old.mul_(momentum).add_(new, alpha=1 - momentum)


def fixed_target(packet, unit):
    x = packet / unit
    wealth = (1 + packet).cumprod(-1)
    peak = torch.cat([torch.ones(len(x), 1), wealth], -1).cummax(-1).values[:, 1:]
    base = torch.stack(
        [
            ((wealth[:, -1] - 1) / unit),
            x.square().mean(-1).sqrt(),
            ((wealth / peak - 1).amin(-1) / unit),
            *[torch.quantile(x, q, dim=-1) for q in (0.1, 0.5, 0.9)],
        ],
        -1,
    )
    blocks = x.reshape(-1, 10, 2).mean(-1)
    return torch.cat([base, blocks], -1)


def losses(model, cases, step, seed, lag):
    history, target, valid, future, weights = cases.batch(step, seed, lag=lag)
    history = tuple(torch.from_numpy(x) for x in history)
    target = torch.tensor(np.nan_to_num(target), dtype=torch.float32)
    valid = torch.from_numpy(valid)
    weights = torch.from_numpy(weights)
    # Batch labels use the same fixed per-name units as evaluation. The current
    # batch omits IDs: derive each scale from the explicit batch scale field below.
    scales = torch.from_numpy(cases._last_batch_scales)
    mean, scale, state = model.parameters_at_issue(history)
    rng = np.random.default_rng([seed, step, 61112511])
    noise = torch.tensor(rng.standard_t(7, (*mean.shape, 32)) * np.sqrt(5 / 7), dtype=torch.float32)
    draws = ((mean[..., None] + scale[..., None] * noise) * scales[..., None]).clamp_min(-1)
    crps = torch_crps(draws, target) / scales
    h_weights = weights[:, None] * valid
    per_horizon = (crps * h_weights).sum(0) / h_weights.sum(0).clamp_min(1e-12)
    proper = per_horizon[h_weights.sum(0) > 0].mean()
    complete = torch.from_numpy(np.isfinite(future).all(-1))
    auxiliary = proper * 0
    if model.arm != "DIRECT" and complete.any():
        packet = torch.from_numpy(future[complete.numpy()])
        unit = cases.transforms["return_unit"]
        target_embedding = (
            fixed_target(packet, unit)
            if model.arm == "FIXED"
            else model.future_target(packet, unit)
        )
        error = (model.predictor(state[complete]) - target_embedding.detach()).square().mean(-1)
        auxiliary = (error * weights[complete]).sum() / weights[complete].sum()
    return proper, auxiliary, int(complete.sum())


def calibrate(model, cases, seed, lag, step):
    if model.arm == "DIRECT":
        return {"status": "no_auxiliary", "weight": 0.0, "measurements": []}
    shared = [p for module in (model.encoder, model.representation) for p in module.parameters()]
    measurements = []
    for k in range(8):
        proper, auxiliary, support = losses(model, cases, step + k, seed + 61112521, lag)
        pg = torch.autograd.grad(proper, shared, retain_graph=True, allow_unused=True)
        ag = torch.autograd.grad(auxiliary, shared, allow_unused=True)

        def norm(values):
            return float(torch.sqrt(sum(v.square().sum() for v in values if v is not None)))

        measurements.append(
            {"proper_norm": norm(pg), "auxiliary_norm": norm(ag), "supported_packets": support}
        )
    p = np.mean([x["proper_norm"] for x in measurements])
    a = np.mean([x["auxiliary_norm"] for x in measurements])
    raw = 0.25 * p / max(a, 1e-30)
    status = "calibrated" if a > 1e-8 and 0.001 <= raw <= 100 else "failed_or_saturated"
    return {
        "status": status,
        "weight": float(np.clip(raw, 0.001, 100)) if a > 1e-8 else 0.0,
        "unclipped_weight": float(raw),
        "measurements": measurements,
    }


def fit_stock(
    cases, directory: Path, arm: str, seed: int, lag: int, data_hash: str, *, stop_after=None
):
    if data_hash != cases.content_hash() or lag != cases.protocol.get("bar_lag_sessions", 0):
        raise ValueError("Pilot data, masks, source evidence or lag differ from the frozen ledger")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = StockModel(arm)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.001, weight_decay=0.01
    )
    contract = {
        "code_hash": source_hash(),
        "data_hash": data_hash,
        "transforms": cases.transforms,
        "protocol": cases.protocol,
        "arm": arm,
        "seed": seed,
        "input_lag_sessions": lag,
        "runtime": {"torch": str(torch.__version__), "device": "cpu", "dtype": "float32"},
    }
    identity = digest(contract)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "last.pt"
    step, elapsed, records, calibration = 0, 0.0, [], None
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["contract_hash"] != identity or saved["contract"] != contract:
            raise ValueError("Stock-pilot resume computation/data/configuration differs")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step, elapsed, records, calibration = (
            saved[k] for k in ("step", "elapsed", "records", "calibration")
        )
        torch.set_rng_state(saved["rng"]["torch"])
        np.random.set_state(saved["rng"]["numpy"])
        random.setstate(saved["rng"]["python"])
    started = time.perf_counter()
    total = cases.protocol["steps"]
    end = min(total, stop_after) if stop_after is not None else total
    while step < end:
        model.train()
        if step == cases.protocol["warmup_steps"] and calibration is None:
            calibration = calibrate(model, cases, seed, lag, step)
        optimizer.zero_grad(set_to_none=True)
        proper, auxiliary, support = losses(model, cases, step, seed, lag)
        weight = calibration["weight"] if calibration else 0.0
        loss = proper + weight * auxiliary
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite financial pilot loss")
        loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        model.update_target(cases.protocol["ema"])
        step += 1
        records.append(
            {
                "step": step,
                "proper": float(proper.detach()),
                "auxiliary": float(auxiliary.detach()),
                "weight": weight,
                "auxiliary_packets": support,
                "gradient_norm": float(grad),
            }
        )
        if step % 100 == 0 or step == end:
            duration = elapsed + time.perf_counter() - started
            payload = {
                "contract": contract,
                "contract_hash": identity,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "sampler_cursor": step,
                "scheduler": "constant_0.001",
                "rng": {
                    "torch": torch.get_rng_state(),
                    "numpy": np.random.get_state(),
                    "python": random.getstate(),
                },
                "precision": "float32",
                "calibration": calibration,
                "elapsed": duration,
                "records": records,
            }
            stream = io.BytesIO()
            torch.save(payload, stream)
            write_bytes(checkpoint, stream.getvalue(), immutable=False)
            write_json(
                directory / "progress.json",
                {
                    "arm": arm,
                    "seed": seed,
                    "lag": lag,
                    "steps": step,
                    "planned": total,
                    "elapsed_seconds": duration,
                    "proper": records[-1]["proper"],
                    "auxiliary_calibration": calibration,
                },
            )
            if step % 500 == 0:
                print(
                    {
                        "arm": arm,
                        "seed": seed,
                        "lag": lag,
                        "steps": step,
                        "seconds": round(duration, 2),
                    },
                    flush=True,
                )
    model.eval()
    result = {
        "status": "complete" if step == total else "checkpointed",
        "arm": arm,
        "seed": seed,
        "lag": lag,
        "steps": step,
        "planned_steps": total,
        "contract_hash": identity,
        "checkpoint_sha256": __import__("hashlib").sha256(checkpoint.read_bytes()).hexdigest(),
        "elapsed_seconds": elapsed + time.perf_counter() - started,
        "calibration": calibration,
        "evidence": "retrospective_financial_pilot",
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    if step == total:
        path = directory / "fit_result.json"
        if path.exists():
            import json

            previous = json.loads(path.read_text())
            if previous["checkpoint_sha256"] != result["checkpoint_sha256"]:
                raise ValueError("Completed financial checkpoint changed")
            result = previous
        else:
            write_json(path, result, immutable=True)
    return model, result


@torch.no_grad()
def stock_draws(model, cases, t, lag, seed=61112531, count=512):
    names = np.arange(len(cases.panel.symbols))
    history = tuple(torch.from_numpy(x) for x in cases.history(t, names, lag))
    mean, scale, state = model.parameters_at_issue(history)
    rng = np.random.default_rng([seed, t, 61112541])
    noise = rng.standard_t(7, (*mean.shape, count)) * np.sqrt(5 / 7)
    units = np.asarray(cases.transforms["target_scales"])
    draws = np.maximum(
        (mean.numpy()[..., None] + scale.numpy()[..., None] * noise) * units[..., None], -1
    )
    return draws, state.numpy()
