"""Deterministic fixture training and profiling; not an E3/E4 financial runner."""

from __future__ import annotations

import copy
import hashlib
import os
import random
import resource
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .schema import digest
from .state import HistoryBatch, ResponseCore


def torch_crps(samples: Tensor, truth: Tensor) -> Tensor:
    """Fair ensemble CRPS, last axis sample, independent distinct-member pairs."""
    count = samples.shape[-1]
    if count < 2:
        raise ValueError("Need at least two independent draws")
    coefficient = 2 * torch.arange(1, count + 1, device=samples.device) - count - 1
    return (samples - truth[..., None]).abs().mean(-1) - (
        samples.sort(-1).values * coefficient
    ).sum(-1) / (count * (count - 1))


def fixture_batch(seed: int = 61111, dates: int = 2, assets: int = 4) -> tuple:
    rng = torch.Generator().manual_seed(seed)
    factors = torch.randn(dates, 146, 3, generator=rng)
    slopes = torch.randn(assets, 3, generator=rng) * 0.3
    returns = torch.einsum("btf,nf->bnt", factors, slopes)
    returns += torch.randn(returns.shape, generator=rng) * 0.5
    values = returns[..., :126, None].expand(-1, -1, -1, 12).clone()
    context = factors[:, :126].repeat(1, 1, 4)
    batch = HistoryBatch(
        values,
        torch.ones_like(values, dtype=torch.bool),
        torch.zeros_like(values),
        context,
        torch.ones_like(context, dtype=torch.bool),
        torch.zeros_like(context),
        torch.ones(dates, assets, dtype=torch.bool),
        torch.zeros(dates),
    )
    return batch, factors[:, 126:], returns[..., 126:]


def fixture_loss(model: ResponseCore, data: tuple, step: int, auxiliary: float = 0.1) -> tuple:
    batch, future_factors, y = data
    b, n = batch.values.shape[:2]
    rng = torch.Generator().manual_seed(81111 + step)
    # Operational scenario factors are independent of the realized future labels.
    factors = torch.randn(b, 32, 20, 3, generator=rng)
    residual = torch.randn(b, 32, n, 20, generator=rng)
    chi_squared = torch.randn(b, 32, 1, 20, 7, generator=rng).square().sum(-1)
    residual *= torch.sqrt(5 / chi_squared)
    paths = model.draw(batch, factors, residual)
    cumulative = (1 + paths).cumprod(-1) - 1
    target = (1 + y * 0.01).cumprod(-1) - 1
    individual, baskets = [], []
    for horizon in (1, 5, 20):
        forecast = cumulative[..., horizon - 1].permute(0, 2, 1)
        actual = target[..., horizon - 1]
        norm = 0.01 * horizon**0.5  # Declared fixture scale, not estimated market units.
        individual.append(torch_crps(forecast, actual).mean() / norm)
        baskets.append(torch_crps(forecast.mean(1), actual.mean(1)).mean() / norm)
    a, beta, scale = model.parameters_at_issue(batch)
    conditional = (
        a[:, None, :, None]
        + torch.einsum("bhf,bnf->bnh", future_factors, beta)[:, None]
        + scale[:, None, :, None] * residual
    )
    paired = torch_crps(conditional.permute(0, 2, 3, 1), y).mean()
    proper = torch.stack(individual).mean() + 0.25 * torch.stack(baskets).mean() + 0.5 * paired
    embedding = model.embedding_loss(batch, future_factors, y)
    return proper + auxiliary * embedding, {"proper": proper, "embedding": embedding}


def source_hash() -> str:
    return digest(
        {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))
        }
    )


def save_checkpoint(
    path: Path,
    model: ResponseCore,
    optimizer: torch.optim.Optimizer,
    step: int,
    *,
    contract_hash: str,
) -> None:
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "sampler_cursor": step,
        "source_hash": source_hash(),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
        "torch_version": str(torch.__version__),
        "scope": "synthetic_fixture_only",
        "contract_hash": contract_hash,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(
    path: Path,
    model: ResponseCore,
    optimizer: torch.optim.Optimizer,
    *,
    contract_hash: str,
) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["source_hash"] != source_hash() or payload["torch_version"] != str(
        torch.__version__
    ):
        raise ValueError("Checkpoint source/runtime differs")
    if payload["contract_hash"] != contract_hash:
        raise ValueError("Checkpoint data/config contract differs")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["torch_rng"])
    np.random.set_state(payload["numpy_rng"])
    random.setstate(payload["python_rng"])
    return int(payload["step"])


def profile_fixture(dates: int = 2, assets: int = 4, warmup: int = 20, steps: int = 100) -> dict:
    torch.manual_seed(61111)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = ResponseCore(torch.randn(8, 3), 1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    data = fixture_batch(dates=dates, assets=assets)
    timings, losses = [], []
    for step in range(warmup + steps):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss, _ = fixture_loss(model, data, step)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite fixture training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        model.update_teacher()
        if step >= warmup:
            timings.append(time.perf_counter() - start)
            losses.append(float(loss.detach()))
    return {
        "scope": "synthetic_shape_and_optimizer_profile_not_financial_skill",
        "device": "cpu",
        "dates": dates,
        "assets": assets,
        "history": 126,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "warmup_steps": warmup,
        "timed_steps": steps,
        "p50_seconds": float(np.median(timings)),
        "p90_seconds": float(np.quantile(timings, 0.9)),
        "peak_process_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        * (1 if sys.platform == "darwin" else 1024),
        "final_fixture_loss": losses[-1],
        "source_hash": source_hash(),
        "torch_version": str(torch.__version__),
        "actual_data_profile_still_required": True,
    }


def check_mps_parity() -> dict:
    result = {
        "scope": "Synthetic forward/backward parity, not full MPS training or financial validation",
        "available": torch.backends.mps.is_available(),
    }
    if not result["available"]:
        return {**result, "passed": None}
    torch.manual_seed(61111)
    cpu = ResponseCore(torch.randn(8, 3), 1.0)
    mps = copy.deepcopy(cpu).to("mps")
    batch, factor_labels, response_labels = fixture_batch()
    moved = HistoryBatch(
        **{
            field.name: (
                getattr(batch, field.name).to("mps")
                if torch.is_tensor(getattr(batch, field.name))
                else getattr(batch, field.name)
            )
            for field in fields(batch)
        }
    )
    generator = torch.Generator().manual_seed(4)
    scenarios = torch.randn(2, 32, 20, 3, generator=generator)
    residuals = torch.randn(2, 32, 4, 20, generator=generator)
    first = cpu.draw(batch, scenarios, residuals)
    second = mps.draw(moved, scenarios.to("mps"), residuals.to("mps"))
    (first.square().mean() + cpu.embedding_loss(batch, factor_labels, response_labels)).backward()
    (
        second.square().mean()
        + mps.embedding_loss(moved, factor_labels.to("mps"), response_labels.to("mps"))
    ).backward()
    torch.mps.synchronize()
    first_gradient = torch.cat([p.grad.flatten() for p in cpu.parameters() if p.grad is not None])
    second_gradient = torch.cat(
        [p.grad.cpu().flatten() for p in mps.parameters() if p.grad is not None]
    )
    difference = float((first - second.cpu()).abs().max().detach())
    relative = float(
        (first_gradient - second_gradient).norm() / first_gradient.norm().clamp_min(1e-12)
    )
    finite = bool(torch.isfinite(second_gradient).all())
    result.update(
        max_return_difference=difference,
        relative_gradient_difference=relative,
        all_gradients_finite=finite,
        declared_output_atol=1e-5,
        declared_relative_gradient_tolerance=1e-3,
        passed=bool(difference < 1e-5 and relative < 1e-3 and finite),
    )
    return result
