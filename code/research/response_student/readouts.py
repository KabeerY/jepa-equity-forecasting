"""Frozen-state observable head replacement, linear controls and exact row exports."""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from torch import nn

from information_expansion.controls import normalized_targets, ridge_target
from information_expansion.dataset import TARGETS

from .common import CONFIG, RUN, read, save, save_torch, setup, sha, utc
from .data import Dataset
from .fit import load_selected
from .model import QueryHead, conditional_per_row, forecast_per_row
from .schedule import build


def observations(data, rows, weight=None):
    from response_function_v2.controls import obs, obs_mask

    raw, norm = data.data, data.norm
    y = np.asarray(raw["y"][rows])
    q = (raw["targets"][rows] - norm["target_center"]) / norm["target_scale"]
    return {
        "q": torch.tensor(np.nan_to_num(q), dtype=torch.float32),
        "valid": torch.tensor(np.isfinite(q)),
        "f": torch.tensor(np.asarray(raw["f"][rows]).copy()),
        "conditional": torch.tensor(
            (obs(y) - norm["conditional_center"]) / norm["conditional_scale"],
            dtype=torch.float32,
        ),
        "conditional_mask": torch.tensor(obs_mask(raw["mask"][rows])),
        "row_weight": torch.ones(len(rows)) / len(rows)
        if weight is None
        else torch.tensor(weight, dtype=torch.float32),
    }


def conditional_error(predicted, batch):
    count = batch["conditional_mask"].sum(1).numpy()
    error = (
        (((predicted - batch["conditional"]) ** 2) * batch["conditional_mask"])
        .sum(1)
        .numpy()
    )
    return np.divide(error, count, out=np.full(error.shape, np.nan), where=count > 0)


def export_original(name, datasets, folder):
    model, _ = load_selected(name)
    state = {}
    model.eval()
    with torch.no_grad():
        for fold, data in datasets.items():
            n = len(data.data["issue"])
            z = np.empty((n, 64), np.float32)
            forecasts = np.empty((n, 8), np.float32)
            conditional = np.empty((n, 4), np.float32)
            for start in range(0, n, 128):
                rows = np.arange(start, min(start + 128, n))
                batch = data.batch(rows)
                result = model.serve(batch["history"], batch["f"])
                z[rows] = result["state"].numpy()
                forecasts[rows] = (
                    result["forecast"].numpy() * data.norm["target_scale"]
                    + data.norm["target_center"]
                )
                conditional[rows] = conditional_error(result["conditional"], batch)
            np.savez_compressed(
                folder / f"{fold}_original.npz",
                forecast=forecasts,
                conditional_mse=conditional,
                state=z,
            )
            state[fold] = z
    return state


class Heads(nn.Module):
    def __init__(self, width=64, raw=False):
        super().__init__()
        self.project = (
            nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.LayerNorm(64))
            if raw
            else nn.Identity()
        )
        self.forecast = nn.Linear(64, 8)
        self.conditional = QueryHead(4)

    def forward(self, z, f):
        z = self.project(z)
        return self.forecast(z), self.conditional(z, f)


def validation(model, x, data):
    allowed = data.view.fit[data.data["asset"]]
    issues = np.asarray(data.data["issue"])
    result = []
    model.eval()
    with torch.no_grad():
        for t in np.unique(issues[allowed]):
            ids = np.flatnonzero(allowed & (issues == t))
            values = []
            for j in range(0, len(ids), 128):
                rows = ids[j : j + 128]
                batch = observations(data, rows)
                a, b = model(torch.tensor(x[rows]), batch["f"])
                loss = 0.5 * forecast_per_row(
                    a, batch["q"], batch["valid"]
                ) + 0.5 * conditional_per_row(
                    b, batch["conditional"], batch["conditional_mask"]
                )
                values.extend(loss.numpy())
            result.append(np.mean(values))
    return float(np.mean(result))


def train_heads(name, values, datasets, folder, raw=False):
    seed = int(name.split("_")[-1])
    cfg = read(CONFIG)
    mean, std = values["fit"].mean(0), np.maximum(values["fit"].std(0), 1e-3)
    x = {
        f: np.clip((z - mean) / std, -10, 10).astype(np.float32)
        for f, z in values.items()
    }
    torch.manual_seed(seed + 100000)
    model = Heads(x["fit"].shape[1], raw)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    schedule = build(
        datasets["fit"].data["issue"],
        seed + 100000,
        cfg["head_replacement_passes"],
        cfg["head_batch_size"],
    )
    per = int(schedule["steps_per_pass"])
    curve, best, best_state = [], float("inf"), None
    for step in range(len(schedule["rows"])):
        assert not (RUN / "STOP").exists(), "Clean readout stop requested"
        ids = schedule["rows"][step]
        ids = ids[ids >= 0]
        batch = observations(
            datasets["fit"], ids, np.full(len(ids), schedule["weights"][step])
        )
        model.train()
        opt.zero_grad(set_to_none=True)
        a, b = model(torch.tensor(x["fit"][ids]), batch["f"])
        perrow = forecast_per_row(
            a, batch["q"], batch["valid"], True
        ) + conditional_per_row(
            b, batch["conditional"], batch["conditional_mask"], True
        )
        loss = (perrow * batch["row_weight"]).sum()
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % per == 0:
            score = validation(model, x["select"], datasets["select"])
            curve.append(
                {"pass": (step + 1) // per, "step": step + 1, "validation": score}
            )
            if score < best:
                best, best_state = (
                    score,
                    {k: v.detach().clone() for k, v in model.state_dict().items()},
                )
    model.load_state_dict(best_state)
    save_torch(
        folder / "replacement_head.pt",
        {
            "model": model.state_dict(),
            "input_mean": mean,
            "input_scale": std,
            "raw": raw,
            "width": x["fit"].shape[1],
        },
    )
    save(
        folder / "replacement_curve.json",
        {
            "records": curve,
            "optimizer_updates": len(schedule["rows"]),
            "selected": min(curve, key=lambda r: r["validation"]),
            "targets": "observed only, no auxiliary teacher",
        },
    )
    model.eval()
    with torch.no_grad():
        for fold, data in datasets.items():
            forecast = np.empty((len(x[fold]), 8), np.float32)
            conditional = np.empty((len(x[fold]), 4), np.float32)
            for j in range(0, len(forecast), 256):
                rows = np.arange(j, min(j + 256, len(forecast)))
                batch = observations(data, rows)
                a, b = model(torch.tensor(x[fold][rows]), batch["f"])
                forecast[rows] = (
                    a.numpy() * data.norm["target_scale"] + data.norm["target_center"]
                )
                conditional[rows] = conditional_error(b, batch)
            np.savez_compressed(
                folder / f"{fold}_replacement.npz",
                forecast=forecast,
                conditional_mse=conditional,
            )
    return len(schedule["rows"])


def linear_forecasts(values, datasets, folder):
    fit, selection = datasets["fit"].data, datasets["select"].data
    mean, scale = values["fit"].mean(0), np.maximum(values["fit"].std(0), 1e-3)
    x = {
        f: np.c_[np.ones(len(z)), np.clip((z - mean) / scale, -10, 10)]
        for f, z in values.items()
    }
    allowed = datasets["select"].view.fit[selection["asset"]]
    yy = normalized_targets(fit)
    target_mean, target_scale = np.nanmean(yy, 0), np.maximum(np.nanstd(yy, 0), 1e-5)
    pred = {f: np.full((len(z), 8), np.nan) for f, z in values.items()}
    records = {}
    for k, name in enumerate(TARGETS):
        result = ridge_target(
            x["fit"],
            (yy[:, k] - target_mean[k]) / target_scale[k],
            fit["issue"],
            x["select"][allowed],
            (normalized_targets(selection)[allowed, k] - target_mean[k])
            / target_scale[k],
            selection["issue"][allowed],
            read(CONFIG)["ridge_penalties"],
        )
        assert result is not None, name
        score, penalty, coef = result
        records[name] = {"penalty": penalty, "coefficient": coef, "validation": score}
        for fold, data in datasets.items():
            pred[fold][:, k] = (x[fold] @ coef) * target_scale[k] + target_mean[k]
            if k >= 5:
                pred[fold][:, k] += np.nan_to_num(data.data["beta"][:, k - 5])
    save(
        folder / "linear_head.json",
        {
            "input_mean": mean,
            "input_scale": scale,
            "target_mean": target_mean,
            "target_scale": target_scale,
            "heads": records,
            "beta_anchor_bypass": True,
        },
    )
    for fold, value in pred.items():
        np.savez_compressed(folder / f"{fold}_linear.npz", forecast=value)


def main(name):
    setup()
    assert read(RUN / "campaign_complete.json")["status"] == "complete"
    folder = RUN / "readouts" / name
    folder.mkdir(parents=True, exist_ok=True)
    assert not (folder / "complete.json").exists()
    datasets = {f: Dataset(f) for f in ("fit", "select", "calibrate", "development")}
    started = time.monotonic()
    raw = name.startswith("RAW_")
    states = (
        {f: np.asarray(d.data["R"]) for f, d in datasets.items()}
        if raw
        else export_original(name, datasets, folder)
    )
    updates = train_heads(name, states, datasets, folder, raw)
    if not raw or name == "RAW_151151":
        linear_forecasts(states, datasets, folder)
    save(
        folder / "complete.json",
        {
            "status": "complete",
            "name": name,
            "head_optimizer_updates": updates,
            "student_optimizer_updates": 0,
            "at_utc": utc(),
            "seconds": time.monotonic() - started,
            "source_sha256": sha(__file__),
            "files": {p.name: sha(p) for p in folder.glob("*") if p.is_file()},
        },
    )
    print(read(folder / "complete.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True)
    main(parser.parse_args().parent)
