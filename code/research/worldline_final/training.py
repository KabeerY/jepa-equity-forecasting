"""Complete-coverage, checkpointable optimizer steps shared by every arm."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from .common import CONFIG, RUN, read
from .data import Dataset
from .model import TrainingModel, specification


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()


def model_spec(*, backbone="attention", history=None, width=None, blocks=None):
    from .common import SOURCE

    return specification(
        read(CONFIG),
        read(SOURCE / "manifest.json"),
        backbone=backbone,
        history=history,
        width=width,
        blocks=blocks,
    )


def make_model(spec, device):
    return TrainingModel(spec, read(RUN / "target_normalization.json")).to(device)


def optimizer_for(model):
    cfg = read(CONFIG)
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )


def epoch_order(ids, rng, batch_size):
    order = rng.permutation(ids)
    # Balanced remainders keep every observation exactly once, without a tiny
    # final batch destabilizing target statistics or discarding one company.
    return np.array_split(order, max(1, int(np.ceil(len(order) / batch_size))))


def step(
    model, optimizer, data, rows, objective, coefficient, update, device, *, warmup=100
):
    cfg = read(CONFIG)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batch = data.batch(rows, device)
    use_teacher = objective in ("MARKET_JEPA", "PRIOR_JEPA") or update < warmup
    future = data.future(rows, device) if use_teacher else None
    weight = 0.0 if update < warmup else coefficient
    loss, stats = model.loss(batch, future, objective, weight)
    if not bool(torch.isfinite(loss).detach().cpu()):
        raise FloatingPointError(f"Nonfinite {objective} loss at update {update}")
    loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], cfg["gradient_clip"]
    )
    if not bool(torch.isfinite(gradient).detach().cpu()):
        raise FloatingPointError(f"Nonfinite {objective} gradient at {update}")
    optimizer.step()
    model.after_step(stats, batch, cfg["ema_decay"])
    return {
        key: float(stats[key].detach().cpu())
        for key in (
            "observable",
            "auxiliary",
            "marginal",
            "conditional",
            "risk",
            "activity",
        )
    } | {
        "loss": float(loss.detach().cpu()),
        "gradient_norm": float(gradient.detach().cpu()),
    }


def save_checkpoint(
    path,
    model,
    optimizer,
    *,
    epoch,
    cursor,
    order,
    rng,
    records,
    updates,
    spec,
    identity,
    best,
):
    device = next(model.parameters()).device.type
    synchronize(device)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "cursor": cursor,
        "order": order,
        "rng": copy.deepcopy(rng.bit_generator.state),
        "torch_rng": torch.get_rng_state(),
        "mps_rng": torch.mps.get_rng_state() if device == "mps" else None,
        "records": records,
        "updates": updates,
        "spec": spec,
        "identity": identity,
        "best": best,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.pt")
    torch.save(state, temporary)
    temporary.replace(path)


def restore_checkpoint(path, model, optimizer, rng, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    rng.bit_generator.state = checkpoint["rng"]
    torch.set_rng_state(checkpoint["torch_rng"].cpu())
    if device == "mps" and checkpoint["mps_rng"] is not None:
        torch.mps.set_rng_state(checkpoint["mps_rng"].cpu())
    return checkpoint


def fit_dataset(view, history=252):
    data = Dataset("fit", view, history)
    ids = np.flatnonzero(data.data["role"] == "fit")
    return data, ids
