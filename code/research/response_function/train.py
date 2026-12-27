"""Four finite coder trajectories, exact resume and chronological selection."""

from __future__ import annotations

import argparse
import random
import time

import numpy as np
import torch

from .common import CONFIG, RUN, atomic_torch, read, save, setup, sha, utc
from .model import (
    FunctionCoder,
    blocked_support,
    make_ema,
    observable,
    observable_mask,
    tensor_batch,
    update_ema,
)


def load_data(name):
    with np.load(RUN / "data" / f"{name}.npz", allow_pickle=False) as values:
        return {key: values[key] for key in values.files}


def sample_batch(data, rng, count):
    rows = rng.integers(len(data["f"]), size=count)
    return tensor_batch(
        {k: v[rows] for k, v in data.items() if k in ("f", "y", "mask")}
    )


@torch.no_grad()
def validate(model, data, reference, regularization=1):
    total = np.zeros(4)
    count = np.zeros(4)
    for i in range(0, len(data["f"]), 32):
        batch = tensor_batch(
            {k: v[i : i + 32] for k, v in data.items() if k in ("f", "y", "mask")}
        )
        support = blocked_support(batch["f"].shape[1])
        prediction = model.estimate(
            batch, batch["f"][:, ~support], reference, regularization, support_only=True
        )["prediction"][..., :4]
        target = observable(batch["y"][:, ~support])
        mask = observable_mask(batch["mask"][:, ~support])
        total += ((prediction - target).square() * mask).sum((0, 1)).numpy()
        count += mask.sum((0, 1)).numpy()
    return {
        "mean": float((total / np.maximum(count, 1)).mean()),
        "coordinates": (total / np.maximum(count, 1)).tolist(),
        "observations": count.tolist(),
    }


def pack(model, ema, optimizer, rng, step, phase, curve, best):
    return {
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "numpy_rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "step": step,
        "phase": phase,
        "curve": curve,
        "best": best,
    }


def fit(seed, basis, resume=False):
    setup()
    cfg = read(CONFIG)
    parent = RUN / "coders" / f"b{basis}_{seed}"
    parent.mkdir(parents=True, exist_ok=True)
    assert not (parent / "complete.json").exists(), (
        "A complete coder cannot be silently overwritten"
    )
    torch.manual_seed(seed)
    random.seed(seed)
    rng = np.random.default_rng(seed)
    model = FunctionCoder(basis, cfg["hidden_width"])
    ema = make_ema(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=1e-4
    )
    curve, best, cursor = [], {}, 0
    if resume:
        value = torch.load(parent / "resume.pt", weights_only=False, map_location="cpu")
        model.load_state_dict(value["model"])
        ema.load_state_dict(value["ema"])
        optimizer.load_state_dict(value["optimizer"])
        rng.bit_generator.state = value["numpy_rng"]
        torch.set_rng_state(value["torch_rng"])
        random.setstate(value["python_rng"])
        cursor, curve, best = value["step"], value["curve"], value["best"]
    started = time.monotonic()
    save(
        parent / "status.json",
        {
            "phase": "running",
            "step": cursor,
            "pid": __import__("os").getpid(),
            "at_utc": utc(),
        },
    )
    total = cfg["synthetic_steps"] + cfg["financial_steps"]
    data, valid, reference = {}, {}, {}
    for phase in ("synthetic", "financial"):
        data[phase] = load_data(
            f"{phase}_train" + ("_60" if phase == "financial" else "")
        )
        valid[phase] = load_data(
            f"{phase}_validation" + ("_60" if phase == "financial" else "")
        )
        reference[phase] = tensor_batch(load_data(f"{phase}_reference"))
    step_times = []
    for step in range(cursor, total + 1):
        phase = "synthetic" if step <= cfg["synthetic_steps"] else "financial"
        if (RUN / "STOP").exists():
            atomic_torch(
                parent / "resume.pt",
                pack(model, ema, optimizer, rng, step, phase, curve, best),
            )
            save(
                parent / "status.json",
                {"phase": "stopped", "step": step, "at_utc": utc()},
            )
            return
        phase = "synthetic" if step <= cfg["synthetic_steps"] else "financial"
        if step % cfg["curve_every"] == 0 or step in (cfg["synthetic_steps"], total):
            score = validate(ema, valid[phase], reference[phase])
            entry = {
                "step": step,
                "phase": phase,
                "validation": score,
                "seconds": time.monotonic() - started,
            }
            curve.append(entry)
            if phase not in best or score["mean"] < best[phase]["loss"]:
                best[phase] = {"loss": score["mean"], "step": step}
                atomic_torch(
                    parent / f"{phase}_selected.pt",
                    pack(model, ema, optimizer, rng, step, phase, curve, best),
                )
            save(parent / "curve.json", {"records": curve, "best": best})
            save(
                parent / "status.json",
                {
                    "phase": phase,
                    "step": step,
                    "validation": score["mean"],
                    "at_utc": utc(),
                },
            )
            print(
                {
                    "parent": parent.name,
                    "step": step,
                    "phase": phase,
                    "validation": score["mean"],
                },
                flush=True,
            )
        if step in (cfg["synthetic_steps"], total):
            atomic_torch(
                parent / f"{phase}_final.pt",
                pack(model, ema, optimizer, rng, step, phase, curve, best),
            )
        if step == cfg["synthetic_steps"] and "financial" not in best:
            initial_financial = validate(
                ema, valid["financial"], reference["financial"]
            )
            curve.append(
                {
                    "step": step,
                    "phase": "financial",
                    "validation": initial_financial,
                    "seconds": time.monotonic() - started,
                }
            )
            best["financial"] = {"loss": initial_financial["mean"], "step": step}
            atomic_torch(
                parent / "financial_selected.pt",
                pack(model, ema, optimizer, rng, step, "financial", curve, best),
            )
        if step == total:
            break
        phase = "synthetic" if step < cfg["synthetic_steps"] else "financial"
        batch = sample_batch(data[phase], rng, cfg["batch_episodes"])
        before = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss, diagnostics = model.loss(
            batch,
            reference[phase],
            reference[phase]["queries"],
            cfg["training_regularization"],
        )
        assert torch.isfinite(loss), (step, diagnostics)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
        assert torch.isfinite(norm), (step, "gradient")
        optimizer.step()
        update_ema(ema, model, cfg["ema"])
        step_times.append(time.monotonic() - before)
        if (step + 1) % cfg["checkpoint_every"] == 0:
            atomic_torch(
                parent / "resume.pt",
                pack(model, ema, optimizer, rng, step + 1, phase, curve, best),
            )
    save(
        parent / "complete.json",
        {
            "status": "complete",
            "at_utc": utc(),
            "seed": seed,
            "basis": basis,
            "optimizer_updates": total,
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "seconds": time.monotonic() - started,
            "median_optimizer_step_seconds": np.median(step_times),
            "best": best,
            "files": {p.name: sha(p) for p in parent.glob("*.pt")},
            "forecast_student_updates": 0,
        },
    )
    save(parent / "status.json", {"phase": "complete", "step": total, "at_utc": utc()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--basis", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    fit(args.seed, args.basis, args.resume)
