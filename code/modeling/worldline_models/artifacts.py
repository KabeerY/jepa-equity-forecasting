from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from worldline_models.config import resolve_path
from worldline_models.data import FeatureDataset, FeatureStore
from worldline_models.models import (
    ContextJEPA,
    StockJEPA,
    representation_model_from_config,
)
from worldline_models.training import select_device


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(slots=True)
class LoadedRepresentationCheckpoint:
    model: StockJEPA | ContextJEPA
    config: dict[str, Any]
    store: FeatureStore
    state: dict[str, Any]
    device: torch.device


def load_representation_checkpoint(
    checkpoint: str | Path,
    *,
    project_root: str | Path,
    device: str = "cpu",
) -> LoadedRepresentationCheckpoint:
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if state.get("module") not in {"m1", "m2"}:
        raise ValueError("checkpoint is not a WORLDLINE M1/M2 representation checkpoint")
    config = state["config"]
    root = Path(project_root).expanduser().resolve()
    store = FeatureStore.open(resolve_path(root, config["data"]["feature_store"]))
    if state["feature_store"] != store.fingerprint():
        raise ValueError("checkpoint feature-store fingerprint does not match the local store")
    domain = "stock" if state["module"] == "m1" else "context"
    selected_device = select_device(device)
    model = representation_model_from_config(config, store.ontology(domain))
    model.load_state_dict(state["model"])
    model.to(selected_device).eval()
    return LoadedRepresentationCheckpoint(model, config, store, state, selected_device)


def _split_dataset(
    loaded: LoadedRepresentationCheckpoint,
    split: str,
    *,
    allow_test: bool,
) -> FeatureDataset:
    config = loaded.config
    data = config["data"]
    domain = "stock" if config["module"] == "m1" else "context"
    role = None
    for candidate in ("train", "validation"):
        if data.get(f"{candidate}_split") == split:
            role = candidate
            break
    start = data.get(f"{role}_start") if role else None
    end = data.get(f"{role}_end") if role else None
    return FeatureDataset(
        loaded.store,
        domain,
        split=split,
        start=start,
        end=end,
        allow_test=allow_test,
    )


def _encoded_columns(
    model: StockJEPA | ContextJEPA,
    values: torch.Tensor,
    missing: torch.Tensor,
) -> dict[str, np.ndarray]:
    encoded = model.encode(values, missing)
    if isinstance(encoded, tuple):
        latent, gamma, beta = encoded
        groups = {"z": latent, "gamma": gamma, "beta": beta}
    else:
        groups = {"z": encoded}
    columns: dict[str, np.ndarray] = {}
    for prefix, tensor in groups.items():
        array = tensor.detach().float().cpu().numpy()
        if not np.isfinite(array).all():
            raise FloatingPointError(f"non-finite {prefix} values during latent export")
        for index in range(array.shape[1]):
            columns[f"{prefix}_{index:03d}"] = array[:, index]
    return columns


@torch.no_grad()
def export_latent_store(
    checkpoint: str | Path,
    *,
    project_root: str | Path,
    output: str | Path,
    splits: tuple[str, ...] = ("train", "validation"),
    allow_test: bool = False,
    device: str = "cpu",
    batch_size: int = 4096,
) -> dict[str, Any]:
    if not splits or batch_size < 1:
        raise ValueError("at least one split and a positive batch size are required")
    if "test" in splits and not allow_test:
        raise PermissionError("test latent export requires allow_test=True")
    loaded = load_representation_checkpoint(
        checkpoint,
        project_root=project_root,
        device=device,
    )
    destination = Path(output).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + f".tmp-{os.getpid()}")
    writer: pq.ParquetWriter | None = None
    rows_by_split: dict[str, int] = {}
    try:
        for split in splits:
            dataset = _split_dataset(loaded, split, allow_test=allow_test)
            rows_by_split[split] = len(dataset)
            for start in range(0, len(dataset), batch_size):
                stop = min(len(dataset), start + batch_size)
                values = torch.from_numpy(dataset.values[start:stop]).to(loaded.device)
                missing = torch.from_numpy(dataset.missing[start:stop]).to(loaded.device).bool()
                identity: dict[str, object] = {
                    "date": dataset.dates[start:stop],
                    "split": [split] * (stop - start),
                }
                if dataset.domain == "stock":
                    codes = dataset.ticker_codes[start:stop]
                    identity["ticker"] = dataset.tickers[codes].tolist()
                table = pa.table({**identity, **_encoded_columns(loaded.model, values, missing)})
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                writer.write_table(table)
        if writer is None:
            raise RuntimeError("latent export produced no rows")
        writer.close()
        writer = None
        temporary.replace(destination)
    finally:
        if writer is not None:
            writer.close()
        if temporary.exists():
            temporary.unlink()
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    manifest = {
        "format_version": 1,
        "module": loaded.config["module"],
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "checkpoint_step": int(loaded.state["step"]),
        "feature_store": loaded.store.fingerprint(),
        "splits": rows_by_split,
        "output": str(destination),
        "output_sha256": _sha256(destination),
        "device": str(loaded.device),
    }
    manifest_path = destination.with_suffix(destination.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest
