"""Fit only on 2015–2018; choose on 2019; no development access here."""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from .common import CONFIG, RUN, read, save, sha, utc
from .data import Cache, quarter_score, subset
from .learning import assert_contract, batches, encode, load_encoder, quarter_weights, ridge, ridge_predict, setup
from .model import Downstream


def name(arm, seed, fraction):
    return f"{arm}_{seed}_f{round(fraction * 100):03d}"


def transforms(data, ids):
    business = np.asarray(data.arrays["business_context"][ids], float)
    center = business.mean(0)
    scale = business.std(0)
    scale = np.where(scale > 1e-8, scale, 1)
    delta = data.arrays["target"][ids] - data.arrays["baseline"][ids]
    ycenter, yscale = delta.mean(0), delta.std(0)
    yscale = np.where(yscale > 1e-6, yscale, .01)
    fcfscale = max(float((delta[:, 0] - delta[:, 1]).std()), .001)
    return {"business_center": center, "business_scale": scale, "target_center": ycenter, "target_scale": yscale, "fcf_scale": fcfscale}


def business_input(data, ids, normal):
    x = (data.arrays["business_context"][ids] - normal["business_center"]) / np.asarray(normal["business_scale"])
    return torch.from_numpy(np.asarray(x, np.float32).clip(-10, 10))


@torch.no_grad()
def predict(model, data, normal, ids=None):
    model.eval()
    ids = np.arange(len(data)) if ids is None else np.asarray(ids)
    out = []
    center = torch.as_tensor(normal["target_center"], dtype=torch.float32)
    scale = torch.as_tensor(normal["target_scale"], dtype=torch.float32)
    for rows in batches(ids, 128):
        baseline = torch.tensor(np.asarray(data.arrays["baseline"][rows]), dtype=torch.float32)
        output = model.serve(data.h(rows), business_input(data, rows, normal), baseline, center, scale)
        out.append(output.numpy())
    return np.concatenate(out)


def fcf_error(prediction, target):
    return abs((prediction[:, 0] - prediction[:, 1]) - (target[:, 0] - target[:, 1]))


def frozen_readout(arm, seed, fraction):
    assert_contract()
    cfg = read(CONFIG)
    setup(seed)
    train, select = Cache("fit"), Cache("select")
    ids = subset(train, fraction, seed)
    encoder, encoder_path = load_encoder(arm, seed)
    zfit, zval = encode(encoder, train, ids), encode(encoder, select)
    xfit = np.c_[zfit, train.arrays["business_context"][ids]]
    xval = np.c_[zval, select.arrays["business_context"]]
    y = train.arrays["target"][ids] - train.arrays["baseline"][ids]
    weights = quarter_weights(train.arrays["quarter"][ids])
    choices = []
    for penalty in cfg["ridge_penalties"]:
        fit = ridge(xfit, y, penalty, weights)
        prediction = ridge_predict(fit, xval) + select.arrays["baseline"]
        score = quarter_score(fcf_error(prediction, select.arrays["target"]), select.arrays["quarter"], select.arrays["role"] == "fit")
        choices.append((score, fit))
    score, best = min(choices, key=lambda v: v[0])
    folder = RUN / "transfer" / name(arm, seed, fraction)
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "frozen_ridge.json", {"fit": best, "selection_mae": score, "selection_grid": [{"score": loss, "penalty": f["penalty"]} for loss, f in choices], "rows": len(ids), "encoder_sha256": sha(encoder_path), "fraction": fraction, "seed": seed, "arm": arm, "optimizer_updates": 0})
    return score


def fit(arm, seed, fraction, to_epoch):
    started = time.monotonic()
    assert_contract()
    cfg = read(CONFIG)
    setup(seed + 100)
    train, select = Cache("fit"), Cache("select")
    ids = subset(train, fraction, seed)
    folder = RUN / "transfer" / name(arm, seed, fraction)
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "frozen_ridge.json").exists():
        frozen_readout(arm, seed, fraction)
        setup(seed + 100)
    model = Downstream(cfg["width"])
    encoder, encoder_path = load_encoder(arm, seed)
    model.encoder.load_state_dict(encoder.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["downstream_learning_rate"], weight_decay=cfg["weight_decay"])
    normal = transforms(train, ids)
    rng = np.random.default_rng(seed + 100)
    weights = np.zeros(len(train), np.float32)
    weights[ids] = quarter_weights(train.arrays["quarter"][ids])
    latest = folder / "latest.pt"
    if latest.exists():
        checkpoint = torch.load(latest, weights_only=False, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        rng.bit_generator.state = checkpoint["rng"]
        torch.set_rng_state(checkpoint["torch_rng"])
        completed, updates, records, best, normal = (checkpoint[k] for k in ("epoch", "updates", "records", "best", "normal"))
    else:
        completed, updates, records, best = 0, 0, [], float("inf")
    assert completed <= to_epoch <= cfg["downstream_max_epochs"]
    center = torch.tensor(normal["target_center"], dtype=torch.float32)
    scale = torch.tensor(normal["target_scale"], dtype=torch.float32)
    for epoch in range(completed + 1, to_epoch + 1):
        model.train()
        losses = []
        for rows in batches(rng.permutation(ids), cfg["downstream_batch"]):
            optimizer.zero_grad(set_to_none=True)
            output = center + scale * model(train.h(rows), business_input(train, rows, normal))
            target = torch.tensor(train.arrays["target"][rows] - train.arrays["baseline"][rows], dtype=torch.float32)
            difference = output - target
            loss_per = (difference[:, 0] - difference[:, 1]).abs() / normal["fcf_scale"] + .25 * (difference.abs() / scale).sum(-1)
            loss = (loss_per * torch.from_numpy(weights[rows])).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite downstream loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_norm_clip"])
            optimizer.step()
            losses.append(float(loss.detach()))
            updates += 1
        if epoch % cfg["downstream_evaluate_every"] == 0:
            prediction = predict(model, select, normal)
            score = quarter_score(fcf_error(prediction, select.arrays["target"]), select.arrays["quarter"], select.arrays["role"] == "fit")
            record = {"epoch": epoch, "updates": updates, "objective_mean": float(np.mean(losses)), "selection_mae": score}
            records.append(record)
            if score < best:
                best = score
                torch.save({"model": model.state_dict(), "normal": normal, "arm": arm, "seed": seed, "fraction": fraction, "encoder_source_sha256": sha(encoder_path), **record}, folder / "selected.pt")
            save(folder / "curves.json", records)
            if epoch % 40 == 0:
                print({"transfer": name(arm, seed, fraction), **record}, flush=True)
        temporary = folder / "latest.tmp.pt"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(), "epoch": epoch, "updates": updates, "records": records, "best": best, "normal": normal}, temporary)
        temporary.replace(latest)
    save(folder / f"completion_to_{to_epoch}.json", {"arm": arm, "seed": seed, "fraction": fraction, "rows": len(ids), "completed_epochs": to_epoch, "updates": updates, "elapsed_this_invocation_s": time.monotonic() - started, "at": utc(), "child_stopped": True, "selected_sha256": sha(folder / "selected.pt")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=["RANDOM", "SUP", "MASK", "JEPA"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--to-epoch", type=int, required=True)
    args = parser.parse_args()
    fit(args.arm, args.seed, args.fraction, args.to_epoch)
