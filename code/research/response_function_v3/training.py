"""Corrected-geometry teacher adaptation; no historical student is present."""

from __future__ import annotations

import argparse
import random
import time

import numpy as np
import torch

from response_function_v2.controls import obs, obs_mask, pooled
from response_function_v2.evaluate import load_model
from response_function_v2.model import (
    blocked_support,
    make_ema,
    tensor_batch,
    update_ema,
)
from response_function_v2.synthetic import TRAIN_FAMILIES
from response_function_v2.train import load_data

from .common import BASE, CONFIG, RUN, atomic_torch, read, save, setup, sha, utc
from .draws import draw, parameters
from .estimator import Estimator
from .geometry import torch_fit, torch_whiten
from .stage_a import point_validation


def rehearsal(seed, count, family=None):
    rng = np.random.default_rng(seed)
    family = TRAIN_FAMILIES[int(rng.integers(4))] if family is None else family
    theta = parameters(seed + 1, count)
    worlds = ("base", "volatility_shift", "correlation_shift")
    a, b = rng.choice(3, 2, replace=False)
    left, _ = draw(seed + 2, theta, 60, family, worlds[a])
    right, _ = draw(seed + 3, theta, 60, family, worlds[b])
    support = blocked_support(60).numpy()
    packet = {}
    for key in ("f", "y", "mask"):
        value = np.empty_like(left[key])
        value[:, support] = left[key][:, : support.sum()]
        value[:, ~support] = right[key][:, : len(support) - support.sum()]
        packet[key] = value
    # Only observations and same-function pairing enter the loss. Parameters
    # and oracle means from the simulator are discarded here.
    return packet


def loss(model, batch, reference, penalty=1.0):
    f, y, mask = batch["f"], batch["y"], batch["mask"]
    support = blocked_support(f.shape[1])
    bq = model.basis(reference["queries"])
    white = torch_whiten(bq)
    psi_q = bq @ white
    p = model.features(y)
    m = model.feature_mask(mask)
    with torch.no_grad():
        prior_gamma = torch_fit(
            (model.basis(reference["f"]) @ white)[None],
            model.features(reference["y"])[None],
            model.feature_mask(reference["mask"])[None],
            0.1,
        )[0]
        prior_values = (psi_q @ prior_gamma).detach()
    # Stop the pooled function itself, not arbitrary moving coefficients.
    # Projection back through the current orthonormal frame keeps coordinate
    # gradients consistent with that fixed function target.
    prior = psi_q.T @ prior_values / len(psi_q)
    gamma = torch_fit(
        model.basis(f[:, support]) @ white, p[:, support], m[:, support], penalty, prior
    )
    predicted = (model.basis(f[:, ~support]) @ white) @ gamma
    target = p[:, ~support].detach()
    valid = m[:, ~support].to(torch.float64)

    def mse(predicted, target, mask):
        return (((predicted - target) ** 2) * mask).sum() / mask.sum().clamp_min(1)

    observable = mse(predicted[..., :4], target[..., :4], valid[..., :4])
    latent = mse(predicted[..., 4:], target[..., 4:], valid[..., 4:])
    decoded = mse(model.decoder(predicted[..., 4:]), target[..., :4], valid[..., :4])
    codec = mse(model.decoder(p[..., 4:]), p[..., :4].detach(), m[..., :4])
    z = p[..., 4:][mask.all(-1)]
    variance = (
        torch.relu(0.1 - z.std(0, unbiased=False)).square().mean()
        if len(z)
        else p.sum() * 0
    )
    total = observable + 0.25 * latent + 0.25 * decoded + 0.25 * codec + 0.05 * variance
    return total, {
        "observable": float(observable.detach()),
        "latent": float(latent.detach()),
        "codec": float(codec.detach()),
    }


def validation_data():
    cfg = read(CONFIG)
    batches = [
        rehearsal(cfg["validation_seed_stage_b"] + i * 100, 32, family)
        for i, family in enumerate(TRAIN_FAMILIES)
    ]
    synthetic = {k: np.concatenate([b[k] for b in batches]) for k in ("f", "y", "mask")}
    financial = load_data("financial_validation_60")
    return financial, synthetic


def reference_loss(data, reference):
    f = pooled(reference)
    support = blocked_support(60).numpy()
    p = np.stack([f(row) for row in data["f"][:, ~support]])
    target = obs(data["y"][:, ~support])
    m = obs_mask(data["mask"][:, ~support])
    return float(
        (((p - target) ** 2 * m).sum((0, 1)) / np.maximum(m.sum((0, 1)), 1)).mean()
    )


def validate(model):
    financial, synthetic = validation_data()
    references = {
        phase: load_data(phase + "_reference") for phase in ("financial", "synthetic")
    }
    results = {}
    for phase, data in [("financial", financial), ("synthetic", synthetic)]:
        estimator = Estimator(references[phase], model)
        value, coordinate = point_validation(estimator, data, 1.0, False)
        baseline = reference_loss(data, references[phase])
        results[phase] = {
            "mse": value,
            "coordinate_mse": coordinate,
            "pooled_mse": baseline,
        }
    results["composite"] = float(
        np.sqrt(
            results["financial"]["mse"]
            / results["financial"]["pooled_mse"]
            * results["synthetic"]["mse"]
            / results["synthetic"]["pooled_mse"]
        )
    )
    return results


def initialize(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    model, state = load_model(BASE / f"coders/b16_{seed}", "synthetic")
    model.train()
    ema = make_ema(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=read(CONFIG)["learning_rate"], weight_decay=1e-4
    )
    return model, ema, optimizer, np.random.default_rng(seed + 3000000), state


def update(model, ema, optimizer, rng, variant, financial, references):
    count = read(CONFIG)["batch_size"]
    rows = rng.integers(len(financial["f"]), size=count)
    extra_seed = int(rng.integers(1_000_000_000))
    batch = tensor_batch(
        {k: v[rows] for k, v in financial.items() if k in ("f", "y", "mask")}
    )
    optimizer.zero_grad(set_to_none=True)
    value, diagnostics = loss(model, batch, references["financial"])
    if variant == "REHEARSAL":
        packet = tensor_batch(rehearsal(extra_seed, count))
        extra, _ = loss(model, packet, references["synthetic"])
        value = value + read(CONFIG)["rehearsal_weight"] * extra
    elif variant == "EXTRA_FINANCIAL":
        second = np.random.default_rng(extra_seed).integers(
            len(financial["f"]), size=count
        )
        packet = tensor_batch(
            {k: v[second] for k, v in financial.items() if k in ("f", "y", "mask")}
        )
        extra, _ = loss(model, packet, references["financial"])
        value = value + read(CONFIG)["rehearsal_weight"] * extra
    assert torch.isfinite(value), diagnostics
    value.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    assert torch.isfinite(norm), diagnostics
    optimizer.step()
    update_ema(ema, model, read(CONFIG)["ema"])
    return float(value.detach())


def pack(model, ema, optimizer, rng, step, curve, best):
    return {
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "step": step,
        "curve": curve,
        "best": best,
    }


def fit(seed, variant, steps):
    setup()
    cfg = read(CONFIG)
    parent = RUN / "stage_b" / f"{variant}_{seed}"
    parent.mkdir(parents=True, exist_ok=True)
    model, ema, opt, rng, initial = initialize(seed)
    cursor = 0
    curve = []
    best = {"score": float("inf"), "step": 0}
    if (parent / "resume.pt").exists():
        value = torch.load(parent / "resume.pt", weights_only=False, map_location="cpu")
        model.load_state_dict(value["model"])
        ema.load_state_dict(value["ema"])
        opt.load_state_dict(value["optimizer"])
        rng.bit_generator.state = value["rng"]
        torch.set_rng_state(value["torch_rng"])
        random.setstate(value["python_rng"])
        cursor = value["step"]
        curve = value["curve"]
        best = value["best"]
    else:
        save(
            parent / "initial.json",
            {
                "source_checkpoint_sha256": sha(
                    BASE / f"coders/b16_{seed}/synthetic_selected.pt"
                ),
                "source_step": initial["step"],
                "variant": variant,
                "new_global_fit_updates": 0,
            },
        )
    financial = load_data("financial_train_60")
    references = {
        phase: tensor_batch(load_data(phase + "_reference"))
        for phase in ("financial", "synthetic")
    }
    started = time.monotonic()
    for step in range(cursor, steps + 1):
        if step % cfg["curve_every"] == 0 and (not curve or curve[-1]["step"] != step):
            score = validate(ema)
            curve.append(
                {
                    "step": step,
                    "validation": score,
                    "seconds": time.monotonic() - started,
                }
            )
            if score["composite"] < best["score"]:
                best = {"score": score["composite"], "step": step}
                atomic_torch(
                    parent / "selected.pt",
                    pack(model, ema, opt, rng, step, curve, best),
                )
            save(parent / "curve.json", {"records": curve, "best": best})
            print(
                {"parent": parent.name, "step": step, "validation": score["composite"]},
                flush=True,
            )
        if step == steps or (RUN / "STOP").exists():
            atomic_torch(
                parent / "resume.pt", pack(model, ema, opt, rng, step, curve, best)
            )
            atomic_torch(
                parent / f"step_{step}.pt",
                pack(model, ema, opt, rng, step, curve, best),
            )
            break
        update(model, ema, opt, rng, variant, financial, references)
        if (step + 1) % 250 == 0:
            atomic_torch(
                parent / "resume.pt", pack(model, ema, opt, rng, step + 1, curve, best)
            )
    save(
        parent / "status.json",
        {
            "phase": "stopped" if (RUN / "STOP").exists() else "round_complete",
            "at_utc": utc(),
            "step": step,
            "variant": variant,
            "best": best,
            "elapsed_seconds": time.monotonic() - started,
            "extra_loss_evaluations_per_update": int(variant != "FINANCIAL"),
            "historical_student_updates": 0,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--variant",
        choices=["FINANCIAL", "REHEARSAL", "EXTRA_FINANCIAL"],
        required=True,
    )
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    fit(args.seed, args.variant, args.steps)
