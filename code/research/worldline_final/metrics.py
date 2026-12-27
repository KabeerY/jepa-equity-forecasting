"""Observable validation selectors; no later development outcomes are opened."""

from __future__ import annotations

import numpy as np
import torch

from .common import RUN, read
from .distributions import crps, log_prob, normal_cdf


def selection_rows(data):
    return np.flatnonzero(data.data["role"] == "issuer_validation")


def chunks(ids, size):
    for first in range(0, len(ids), size):
        yield ids[first : first + size]


def date_mean(values, mask, date_index):
    values, mask = np.asarray(values), np.asarray(mask, bool)
    good = mask & np.isfinite(values)
    n = int(date_index.max()) + 1 if len(date_index) else 0
    count = np.bincount(date_index[good], minlength=n)
    total = np.bincount(date_index[good], weights=values[good], minlength=n)
    return float(np.mean(total[count > 0] / count[count > 0]))


@torch.no_grad()
def validate(model, data, device, ids=None, batch_size=512):
    model.eval()
    ids = selection_rows(data) if ids is None else np.asarray(ids)
    normal = read(RUN / "target_normalization.json")
    errors = {
        key: [] for key in ("crps", "nll", "conditional", "risk", "activity", "brier")
    }
    states = []
    for rows in chunks(ids, batch_size):
        batch = data.batch(rows, device)
        result = model(batch, batch["condition"])
        errors["crps"].append(
            crps(
                batch["target"], result["weights"], result["location"], result["scale"]
            )
            .cpu()
            .numpy()
        )
        errors["nll"].append(
            -log_prob(
                batch["target"], result["weights"], result["location"], result["scale"]
            )
            .cpu()
            .numpy()
        )
        response = (
            (batch["target"][:, 2] - result["conditional_location"][:, 2])
            / result["reference_scale"][:, 2]
        ).square()
        errors["conditional"].append(response.cpu().numpy())
        risk_prediction = (
            batch["sigma_daily"].log()
            + normal["risk"]["center"]
            + normal["risk"]["scale"] * result["risk_delta"]
        )
        errors["risk"].append(
            (risk_prediction - batch["log_risk"]).square().cpu().numpy()
        )
        activity_prediction = (
            normal["activity"]["center"]
            + normal["activity"]["scale"] * result["activity"]
        )
        errors["activity"].append(
            (activity_prediction - batch["activity"]).square().cpu().numpy()
        )
        p_up = (
            result["weights"] * normal_cdf(result["location"] / result["scale"])
        ).sum(-1)
        errors["brier"].append(
            (p_up - (batch["target"] > 0).to(p_up.dtype)).square().cpu().numpy()
        )
        if sum(len(x) for x in states) < 2048:
            states.append(result["state"].cpu().numpy())
    arrays = {key: np.concatenate(value) for key, value in errors.items()}
    dates = np.asarray(data.data["date_index"][ids])
    ymask = np.asarray(data.data["target_mask"][ids])
    c_mask = ymask[:, 2] & np.asarray(data.data["condition_mask"][ids, 2])
    risk_mask, activity_mask = (
        np.asarray(data.data[key][ids]) for key in ("risk_mask", "activity_mask")
    )
    per_h = [date_mean(arrays["crps"][:, j], ymask[:, j], dates) for j in range(3)]
    conditional = date_mean(arrays["conditional"], c_mask, dates)
    risk = date_mean(arrays["risk"], risk_mask, dates)
    activity = date_mean(arrays["activity"], activity_mask, dates)
    serving = float(np.mean(np.asarray(per_h) / normal["crps_reference"]))
    response = (
        0.5 * conditional / normal["conditional_reference_mse"]
        + 0.25 * risk / normal["risk"]["reference_mse"]
        + 0.25 * activity / normal["activity"]["reference_mse"]
    )
    state = np.concatenate(states)[:2048]
    from .model import state_rank

    record = {
        "serving_score": serving,
        "response_score": float(response),
        "crps": per_h,
        "nll": [date_mean(arrays["nll"][:, j], ymask[:, j], dates) for j in range(3)],
        "direction_brier": [
            date_mean(arrays["brier"][:, j], ymask[:, j], dates) for j in range(3)
        ],
        "conditional_mse": conditional,
        "risk_mse": risk,
        "activity_mse": activity,
        "state_variance": float(state.var(0).mean()),
        "state_effective_rank": state_rank(state),
        "rows": len(ids),
        "issuer_role": "issuer_validation",
        "fold": data.fold,
        "dates": len(set(data.data["issue"][ids])),
    }
    if not all(np.isfinite(record[key]) for key in ("serving_score", "response_score")):
        raise FloatingPointError("Nonfinite validation criterion")
    return record
