"""Bounded, checkpointed pretraining; selection observes a fixed financial probe."""

from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import torch

from .common import CONFIG, RUN, read, save, sha, utc
from .data import Cache
from .learning import assert_contract, batches, encode, quarter_weights, ridge, ridge_predict, setup
from .model import Pretrainer, effective_rank


def probe(encoder, data):
    cfg = read(CONFIG)
    rng = np.random.default_rng(151180)
    ids = {role: np.flatnonzero(data.arrays["role"] == role) for role in ("fit", "issuer_validation")}
    for role, size in (("fit", cfg["probe_fit_rows"]), ("issuer_validation", cfg["probe_validation_rows"])):
        ids[role] = np.sort(rng.choice(ids[role], min(size, len(ids[role])), replace=False))
    states = {role: encode(encoder, data, rows) for role, rows in ids.items()}
    qfit, mask = data.q(ids["fit"])
    target = np.where(mask[:, :20].numpy(), qfit[:, :20].numpy(), np.nan)
    xfit, xval = states["fit"], states["issuer_validation"]
    weights = quarter_weights(data.arrays["issue"][ids["fit"]])
    fit = ridge(xfit, target, 10, weights)
    qval, mask = data.q(ids["issuer_validation"])
    prediction = ridge_predict(fit, xval)
    error = np.where(mask[:, :20].numpy(), (prediction - qval[:, :20].numpy())**2, np.nan)
    per_row = np.nanmean(error, 1)
    dates = data.arrays["issue"][ids["issuer_validation"]]
    loss = float(np.mean([per_row[dates == day].mean() for day in np.unique(dates)]))
    return {
        "observable_probe_mse": loss, "fit_rows": len(xfit), "validation_rows": len(xval),
        "state_variance": float(xval.var(0).mean()),
        "effective_rank": effective_rank(torch.from_numpy(xval)),
        "per_outcome_mse": np.nanmean(error, 0).tolist(),
        "downstream_business_labels_in_probe": False,
    }


def step(model, arm, data, rows, index, cfg, optimizer):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    history = data.h(rows)
    if arm == "SUP":
        q, valid = data.q(rows)
        loss = model.supervised_loss(history, q, valid)
    elif arm == "MASK":
        loss = model.reconstruction_loss(history, index % 4)
    elif arm == "JEPA":
        horizon_index = index % 3
        future = data.future(rows, cfg["pretraining_horizons"][horizon_index])
        loss, _ = model.jepa(history, future, horizon_index)
    else:
        raise ValueError(arm)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"{arm} nonfinite training loss at {index}")
    loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_norm_clip"])
    optimizer.step()
    return float(loss.detach()), float(gradient)


def fit(arm, seed, to_pass):
    started = time.monotonic()
    assert_contract()
    cfg = read(CONFIG)
    setup(seed)
    data = Cache("pretrain")
    ids = np.flatnonzero(data.arrays["role"] == "fit")
    folder = RUN / "pretrain" / f"{arm}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    model = Pretrainer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["pretraining_learning_rate"], weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(seed)
    latest = folder / "latest.pt"
    if latest.exists():
        checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        rng.bit_generator.state = checkpoint["rng"]
        torch.set_rng_state(checkpoint["torch_rng"])
        completed, updates, records, best = (checkpoint[k] for k in ("pass", "updates", "records", "best"))
    else:
        completed, updates, records, best = 0, 0, [], float("inf")
        initial = RUN / "pretrain" / f"INITIAL_{seed}.pt"
        # Each arm is initialized before any arm-specific RNG/gradient operation.
        if not initial.exists():
            torch.save({"encoder": copy.deepcopy(model.encoder.state_dict()), "seed": seed, "updates": 0}, initial)
        else:
            frozen = torch.load(initial, weights_only=False, map_location="cpu")["encoder"]
            assert all(torch.equal(v, frozen[k]) for k, v in model.encoder.state_dict().items())
    assert completed <= to_pass <= cfg["pretraining_max_passes"]
    for epoch in range(completed + 1, to_pass + 1):
        losses, gradients = [], []
        for rows in batches(rng.permutation(ids), cfg["pretraining_batch"]):
            loss, gradient = step(model, arm, data, rows, updates + seed, cfg, optimizer)
            losses.append(loss)
            gradients.append(gradient)
            updates += 1
        if epoch % cfg["pretraining_evaluate_every"] == 0:
            result = probe(model.encoder, data)
            record = {"pass": epoch, "updates": updates, "objective_mean": float(np.mean(losses)), "gradient_mean": float(np.mean(gradients)), **result}
            records.append(record)
            if result["observable_probe_mse"] < best:
                best = result["observable_probe_mse"]
                torch.save({"encoder": copy.deepcopy(model.encoder.state_dict()), "model": copy.deepcopy(model.state_dict()), "seed": seed, "arm": arm, **record}, folder / "selected.pt")
            save(folder / "curves.json", records)
            print({"pretrain": f"{arm}_{seed}", **record}, flush=True)
        checkpoint = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(), "pass": epoch, "updates": updates, "records": records, "best": best,
        }
        temporary = folder / "latest.tmp.pt"
        torch.save(checkpoint, temporary)
        temporary.replace(latest)
    save(folder / f"completion_to_{to_pass}.json", {"arm": arm, "seed": seed, "completed_passes": to_pass, "updates": updates, "elapsed_this_invocation_s": time.monotonic() - started, "at": utc(), "selected_sha256": sha(folder / "selected.pt"), "child_stopped": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["SUP", "MASK", "JEPA"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--to-pass", type=int, required=True)
    args = parser.parse_args()
    fit(args.arm, args.seed, args.to_pass)
