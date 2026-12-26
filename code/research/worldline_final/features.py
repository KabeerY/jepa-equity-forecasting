"""Shared issue-only tabular summaries and streamed frozen encoder caches."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .common import RUN, read, save, sha
from .metrics import chunks
from .model import ForecastModel


def raw_batch(data, rows):
    h = data.history(rows)
    t, a = data.data["issue"][rows], data.data["asset"][rows]
    prior = np.asarray(data.prior[t, a])
    mask = np.isfinite(data.raw_prior[t, a])
    pieces = [
        prior,
        mask,
        h["stock"][:, -1],
        h["stock_mask"][:, -1],
        h["context"][:, -1],
        h["context_mask"][:, -1],
    ]
    for key in (
        "facts",
        "facts_mask",
        "facts_known",
        "facts_age",
        "facts_period_age",
        "stock_age",
        "context_age",
        "counts",
        "filing_values",
        "filing_mask",
        "filing_known",
        "filing_age",
        "filing_period_age",
        "filing_available",
    ):
        pieces.append(h[key].reshape(len(rows), -1))
    # Fixed temporal summaries retain long/short return and activity context.
    for width in (5, 20, 60, 126, 252):
        values = h["stock"][:, -width:, [0, 8]]
        valid = h["stock_mask"][:, -width:, [0, 8]]
        count = valid.sum(1)
        pieces.extend(
            (
                (values * valid).sum(1) / np.maximum(count, 1),
                np.sqrt((values**2 * valid).sum(1) / np.maximum(count, 1)),
                count / width,
            )
        )
    x = np.concatenate(pieces, axis=1).astype(np.float32)
    assert np.isfinite(x).all()
    return x


def raw_cache(data):
    folder = RUN / "features" / data.view
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (data.fold + "_raw.npy")
    receipt = path.with_suffix(".json")
    if receipt.exists():
        meta = read(receipt)
        assert meta["data_manifest_sha256"] == sha(RUN / "data_manifest.json")
        return np.load(path, mmap_mode="r")
    sample = raw_batch(data, np.arange(min(2, len(data))))
    out = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=(len(data), sample.shape[1])
    )
    for rows in chunks(np.arange(len(data)), 512):
        out[rows] = raw_batch(data, rows)
    out.flush()
    save(
        receipt,
        {
            "shape": out.shape,
            "sha256": sha(path),
            "data_manifest_sha256": sha(RUN / "data_manifest.json"),
            "information": "known issue inputs only; fixed summaries, not full raw histories",
        },
    )
    return np.load(path, mmap_mode="r")


@torch.no_grad()
def state_cache(data, checkpoint, device="mps"):
    checkpoint = Path(checkpoint)
    name = sha(checkpoint)[:20]
    folder = RUN / "states" / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (data.fold + ".npy")
    receipt = path.with_suffix(".json")
    if receipt.exists():
        assert read(receipt)["checkpoint_sha256"] == sha(checkpoint)
        return np.load(path, mmap_mode="r")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["source_view"] == data.view
    model = ForecastModel(payload["spec"]).to(device).eval()
    model.load_state_dict(payload["state_dict"], strict=True)
    out = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=(len(data), payload["spec"]["width"])
    )
    for rows in chunks(np.arange(len(data)), 512):
        # Neither future conditions nor observed targets are requested.
        out[rows] = (
            model.encoder(data.batch(rows, device, with_targets=False)["history"])
            .cpu()
            .numpy()
        )
    out.flush()
    save(
        receipt,
        {
            "shape": out.shape,
            "sha256": sha(path),
            "checkpoint_sha256": sha(checkpoint),
            "future_labels_or_conditions_read": False,
            "encoder_only": True,
        },
    )
    return np.load(path, mmap_mode="r")


def targets(data):
    normal = read(RUN / "target_normalization.json")
    sigma = np.asarray(data.data["sigma_daily"])
    horizons = np.sqrt([1, 5, 20])
    y = np.asarray(data.data["target"]) / (sigma[:, None] * horizons)
    risk = (
        np.asarray(data.data["log_risk"]) - np.log(sigma) - normal["risk"]["center"]
    ) / normal["risk"]["scale"]
    activity = (
        np.asarray(data.data["activity"]) - normal["activity"]["center"]
    ) / normal["activity"]["scale"]
    condition = np.asarray(data.data["condition"][:, 2])
    baseline = (
        np.asarray(data.data["beta"])
        * condition[:, :3]
        * np.asarray(data.data["factor_rms"])
        * np.sqrt(20)
    ).sum(-1)
    conditional = (np.asarray(data.data["target"][:, 2]) - baseline) / (
        sigma * np.sqrt(20)
    )
    values = np.column_stack((y, risk, activity, conditional)).astype(np.float32)
    masks = np.column_stack(
        (
            data.data["target_mask"],
            data.data["risk_mask"],
            data.data["activity_mask"],
            data.data["target_mask"][:, 2] & data.data["condition_mask"][:, 2],
        )
    )
    weights = data.group_weights[:, [0, 1, 2, 4, 5, 3]]
    return np.where(masks, values, 0), masks, weights


def readout_parameters(prediction, data):
    normal = read(RUN / "target_normalization.json")
    sigma = np.asarray(data.data["sigma_daily"])
    mean = prediction[:, :3] * sigma[:, None] * np.sqrt([1, 5, 20])
    delta = normal["risk"]["center"] + normal["risk"]["scale"] * prediction[:, 3]
    # Shared law and safeguards for every readout; no favorable head repair.
    scale = (
        sigma[:, None] * np.sqrt([1, 5, 20]) * np.exp(np.clip(delta, -5, 5))[:, None]
    )
    return (
        np.ones((*mean.shape, 1), np.float32),
        np.clip(mean, -3, 3)[..., None].astype(np.float32),
        np.clip(scale, 1e-5, 3)[..., None].astype(np.float32),
    )
