"""Identical ridge and compact nonlinear heads on frozen historical states."""

from __future__ import annotations

import gc

import numpy as np
import torch
from torch import nn

from .assessment import auxiliary_from_readout, score
from .common import CONFIG, RUN, read, save, setup, utc
from .features import raw_cache, readout_parameters, state_cache, targets
from .metrics import chunks
from .training import epoch_order


class Design:
    def __init__(self, raw, state=None):
        self.raw, self.state = raw, state
        self.width = raw.shape[1] + (0 if state is None else state.shape[1])
        self.interaction_width = 13 + (0 if state is None else state.shape[1])

    def base(self, rows):
        values = [np.asarray(self.raw[rows])]
        if self.state is not None:
            values.append(np.asarray(self.state[rows]))
        return np.concatenate(values, axis=1).astype(np.float32)

    def interaction(self, rows):
        values = [np.asarray(self.raw[rows, :13])]
        if self.state is not None:
            values.append(np.asarray(self.state[rows]))
        return np.concatenate(values, axis=1)

    def linear(self, rows, condition=None):
        base = self.base(rows)
        if condition is None:
            return base
        u = np.asarray(condition[rows])
        interactions = self.interaction(rows)
        return np.concatenate(
            (
                base,
                u,
                (interactions[:, :, None] * u[:, None, :]).reshape(len(rows), -1),
            ),
            axis=1,
        )


def register(name, family, parent):
    path = RUN / "readout_ledger.json"
    ledger = read(path) if path.exists() else {"maximum": 30, "fits": {}}
    key = name + "_" + family
    if key not in ledger["fits"]:
        assert len(ledger["fits"]) < ledger["maximum"], (
            "Frozen-state readout budget exhausted"
        )
        ledger["fits"][key] = {
            "parent": parent,
            "family": family,
            "registered": utc(),
            "status": "registered",
        }
        save(path, ledger)
    return key


def update(name, **fields):
    path = RUN / "readout_ledger.json"
    ledger = read(path)
    ledger["fits"][name].update(fields)
    save(path, ledger)


def ridge_candidates(design, data):
    """Six fixed penalties; weighted sufficient statistics, no outcome subsampling."""
    penalties = read(CONFIG)["ridge_penalties"]
    y, masks, weights = targets(data)
    condition = np.asarray(data.data["condition"][:, 2])
    result = []
    for task in range(6):
        ids = np.flatnonzero((data.data["role"] == "fit") & masks[:, task])
        use_condition = condition if task == 5 else None
        p = design.width + (6 + design.interaction_width * 6 if task == 5 else 0)
        xx, xy = np.zeros((p, p)), np.zeros(p)
        sx, sy, total = np.zeros(p), 0.0, 0.0
        for rows in chunks(ids, 4096):
            x = design.linear(rows, use_condition).astype(float)
            w, value = weights[rows, task].astype(float), y[rows, task].astype(float)
            wx = w[:, None] * x
            xx += x.T @ wx
            xy += x.T @ (w * value)
            sx += wx.sum(0)
            sy += float(w @ value)
            total += float(w.sum())
        mx, my = sx / total, sy / total
        covariance = xx / total - np.outer(mx, mx)
        rhs = xy / total - mx * my
        eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2)
        projected = eigenvectors.T @ rhs
        fits = []
        for penalty in penalties:
            coefficients = eigenvectors @ (
                projected / (np.maximum(eigenvalues, 0) + penalty)
            )
            fits.append(
                (coefficients.astype(np.float32), float(my - mx @ coefficients))
            )
        result.append(fits)
    return [
        {"penalty": penalty, "tasks": [result[j][k] for j in range(6)]}
        for k, penalty in enumerate(penalties)
    ]


def ridge_predict(candidate, design, data):
    prediction = np.empty((len(data), 6), np.float32)
    condition = np.asarray(data.data["condition"][:, 2])
    for rows in chunks(np.arange(len(data)), 2048):
        x = design.base(rows)
        for task, (coef, intercept) in enumerate(candidate["tasks"]):
            values = design.linear(rows, condition) if task == 5 else x
            prediction[rows, task] = values @ coef + intercept
    return prediction


def predict_score(prediction, data, role="issuer_validation"):
    return score(
        readout_parameters(prediction, data),
        auxiliary_from_readout(prediction, data),
        data,
        role,
    )


def fit_ridge(name, parent, fit_data, select_data, design_fit, design_select):
    key = register(name, "ridge", parent)
    folder = RUN / "readouts" / key
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "model.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    candidates = ridge_candidates(design_fit, fit_data)
    records = []
    for candidate in candidates:
        prediction = ridge_predict(candidate, design_select, select_data)
        report, _ = predict_score(prediction, select_data)
        records.append({"penalty": candidate["penalty"], "validation": report})
    best = min(
        range(len(records)),
        key=lambda j: (records[j]["validation"]["response_score"], j),
    )
    payload = {
        "family": "ridge",
        "candidate": candidates[best],
        "validation": records,
        "selection": "minimum response-state validation; six fixed penalties",
        "fit_rows": int((fit_data.data["role"] == "fit").sum()),
        "parent": parent,
    }
    torch.save(payload, path)
    update(
        key,
        status="complete",
        penalties_tried=len(candidates),
        model=str(path.relative_to(RUN)),
    )
    print({"readout": key, "complete": True, "validation": records[best]}, flush=True)
    return payload


class CompactHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(width, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.output = nn.Linear(128, 12)
        nn.init.normal_(self.output.weight, std=0.001)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, u):
        values = self.output(self.body(x))
        # Three marginal means; risk/activity; conditional bias+six loadings.
        mean = 3 * torch.tanh(values[:, :3] / 3)
        conditional = values[:, 5] + (values[:, 6:12] * u).sum(-1)
        return torch.cat((mean, values[:, 3:5], conditional[:, None]), axis=1)


@torch.no_grad()
def nonlinear_predict(model, design, data, device):
    model.eval()
    prediction = np.empty((len(data), 6), np.float32)
    for rows in chunks(np.arange(len(data)), 2048):
        x = torch.as_tensor(design.base(rows), device=device)
        u = torch.tensor(np.asarray(data.data["condition"][rows, 2]), device=device)
        prediction[rows] = model(x, u).cpu().numpy()
    return prediction


def fit_nonlinear(
    name,
    parent,
    fit_data,
    select_data,
    design_fit,
    design_select,
    passes=12,
    device="mps",
):
    cfg = read(CONFIG)
    key = register(name, "nonlinear", parent)
    folder = RUN / "readouts" / key
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "resume.pt"
    setup(parent["seed"])
    model = CompactHead(design_fit.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(parent["seed"])
    epoch, cursor, order, updates = 0, 0, None, 0
    records, best = [], float("inf")
    if path.exists():
        state = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"].cpu())
        if device == "mps" and state.get("mps_rng") is not None:
            torch.mps.set_rng_state(state["mps_rng"].cpu())
        epoch, cursor, order, updates = (
            state["epoch"],
            state["cursor"],
            state["order"],
            state["updates"],
        )
        records, best = state["records"], state["best"]
    values, masks, weights = targets(fit_data)
    ids = np.flatnonzero(fit_data.data["role"] == "fit")
    normal = read(RUN / "target_normalization.json")

    def persist():
        temp = path.with_suffix(".tmp.pt")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "mps_rng": torch.mps.get_rng_state() if device == "mps" else None,
                "epoch": epoch,
                "cursor": cursor,
                "order": order,
                "updates": updates,
                "records": records,
                "best": best,
            },
            temp,
        )
        temp.replace(path)
        update(
            key,
            status="running" if epoch < passes else "complete_budget",
            passes=epoch,
            optimizer_updates=updates,
            curves=records,
        )

    while epoch < passes:
        if order is None:
            order = epoch_order(ids, rng, 1024)
            cursor = 0
        model.train()
        while cursor < len(order):
            from .fit import STOP_REQUESTED

            if STOP_REQUESTED or (RUN / "PAUSE_REQUESTED").exists():
                persist()
                raise InterruptedError(
                    "Readout paused after saving optimizer and cursor"
                )
            rows = order[cursor]
            x = torch.as_tensor(design_fit.base(rows), device=device)
            u = torch.tensor(
                np.asarray(fit_data.data["condition"][rows, 2]), device=device
            )
            u = torch.where(torch.isfinite(u), u, 0)
            y = torch.tensor(values[rows], device=device)
            mask = torch.tensor(masks[rows], device=device)
            w = torch.tensor(weights[rows], device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, u)
            error = (prediction - y).square()
            # Known-risk standardized observed errors; fixed loss balance.
            loss = (
                (error[:, :3] * w[:, :3] * mask[:, :3]).mean()
                + 0.125 * (error[:, 3] * w[:, 3] * mask[:, 3]).mean()
                + 0.125 * (error[:, 4] * w[:, 4] * mask[:, 4]).mean()
                + 0.25 * (error[:, 5] * w[:, 5] * mask[:, 5]).mean()
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite common head {key}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            optimizer.step()
            updates += 1
            cursor += 1
            if updates % 1000 == 0:
                persist()
        prediction = nonlinear_predict(model, design_select, select_data, device)
        report, _ = predict_score(prediction, select_data)
        records.append(
            {
                "pass_number": epoch + 1,
                "serving_score": report["forecast_score"],
                "response_score": report["response_score"],
            }
        )
        if report["response_score"] < best:
            best = report["response_score"]
            torch.save(
                {
                    "family": "nonlinear",
                    "state_dict": {
                        k: v.detach().cpu() for k, v in model.state_dict().items()
                    },
                    "width": design_fit.width,
                    "parent": parent,
                    "validation": report,
                    "pass_number": epoch + 1,
                },
                folder / "model.pt",
            )
        epoch += 1
        order, cursor = None, 0
        persist()
    model = optimizer = None
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return {
        "curves": records,
        "completed_passes": epoch,
        "model": str((folder / "model.pt").relative_to(RUN)),
        "best_response": best,
        "configuration_count": 1,
        "maximum_passes": cfg["max_passes"],
        "risk_center": normal["risk"]["center"],
    }


def designs(data, checkpoint, device="mps"):
    return Design(raw_cache(data), state_cache(data, checkpoint, device))
