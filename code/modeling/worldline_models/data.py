from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch.utils.data import BatchSampler, Dataset

from worldline_models.ontology import FeatureOntology


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class FeatureStore:
    root: Path
    dataset_version: str
    registry_path: Path
    split_manifest_path: Path
    artifact_manifest_path: Path | None

    @classmethod
    def open(cls, root: str | Path) -> FeatureStore:
        resolved = Path(root).expanduser().resolve()
        registry_path = resolved / "feature_registry.json"
        split_path = resolved / "split_manifest.json"
        if not registry_path.exists() or not split_path.exists():
            raise FileNotFoundError(f"not a frozen WORLDLINE feature store: {resolved}")
        registry = json.loads(registry_path.read_text())
        split = json.loads(split_path.read_text())
        if registry["dataset_version"] != split["dataset_version"]:
            raise ValueError("registry and split manifest dataset versions disagree")
        artifact_manifest = (
            resolved.parents[2]
            / "manifests"
            / "feature_store"
            / f"{registry['dataset_version']}.json"
        )
        return cls(
            resolved,
            registry["dataset_version"],
            registry_path,
            split_path,
            artifact_manifest if artifact_manifest.exists() else None,
        )

    def ontology(self, domain: str) -> FeatureOntology:
        return FeatureOntology.from_registry(self.registry_path, domain)

    def fingerprint(self) -> dict[str, str]:
        fingerprint = {
            "dataset_version": self.dataset_version,
            "feature_registry_sha256": _sha256(self.registry_path),
            "split_manifest_sha256": _sha256(self.split_manifest_path),
        }
        if self.artifact_manifest_path:
            manifest = json.loads(self.artifact_manifest_path.read_text())
            for name in (
                "stock_values",
                "stock_missing_mask",
                "context_values",
                "context_missing_mask",
            ):
                fingerprint[f"{name}_sha256"] = manifest["outputs"][name]["sha256"]
        return fingerprint


def _filters(split: str, start: str | None, end: str | None) -> list[tuple[str, str, object]]:
    filters: list[tuple[str, str, object]] = [("split", "=", split)]
    if start:
        filters.append(("date", ">=", datetime.fromisoformat(start)))
    if end:
        filters.append(("date", "<=", datetime.fromisoformat(end)))
    return filters


class FeatureDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """An aligned immutable value/mask slice loaded from the frozen Parquet store."""

    def __init__(
        self,
        store: FeatureStore,
        domain: str,
        *,
        split: str,
        start: str | None = None,
        end: str | None = None,
        allow_test: bool = False,
    ) -> None:
        if split == "test" and not allow_test:
            raise PermissionError(
                "the final test split is locked; pass allow_test=True deliberately"
            )
        self.store = store
        self.domain = domain
        self.ontology = store.ontology(domain)
        identity = ["date", "ticker", "split"] if domain == "stock" else ["date", "split"]
        value_path = store.root / f"{domain}_values.parquet"
        missing_path = store.root / f"{domain}_missing_mask.parquet"
        selected = _filters(split, start, end)
        value_table = pq.read_table(
            value_path,
            columns=[*identity, *self.ontology.names],
            filters=selected,
        )
        missing_table = pq.read_table(
            missing_path,
            columns=[*identity, *self.ontology.names],
            filters=selected,
        )
        if value_table.num_rows == 0:
            raise ValueError(f"no {domain} rows for split={split}, start={start}, end={end}")
        for key in identity:
            aligned = pc.all(pc.equal(value_table[key], missing_table[key])).as_py()
            if not aligned:
                raise ValueError(f"value and missing-mask rows are misaligned on {key}")
        self.values = np.column_stack(
            [value_table[name].to_numpy(zero_copy_only=False) for name in self.ontology.names]
        ).astype(np.float32, copy=False)
        self.missing = np.column_stack(
            [missing_table[name].to_numpy(zero_copy_only=False) for name in self.ontology.names]
        ).astype(np.bool_, copy=False)
        self.dates = value_table["date"].to_numpy(zero_copy_only=False).astype("datetime64[ns]")
        _, date_codes = np.unique(self.dates.astype("datetime64[D]"), return_inverse=True)
        self.date_codes = date_codes.astype(np.int32, copy=False)
        if domain == "stock":
            tickers = np.asarray(value_table["ticker"].to_pylist(), dtype=object)
            unique, codes = np.unique(tickers, return_inverse=True)
            self.tickers = unique
            self.ticker_codes = codes.astype(np.int32, copy=False)
        else:
            self.tickers = np.asarray([], dtype=object)
            self.ticker_codes = np.zeros(len(self.values), dtype=np.int32)

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.values[index]),
            torch.from_numpy(self.missing[index]),
            torch.tensor(index, dtype=torch.long),
        )


class TickerBalancedBatchSampler(BatchSampler):
    """Uniformly sample entities and dates without using future sector classifications."""

    def __init__(
        self,
        ticker_codes: np.ndarray,
        *,
        batch_size: int,
        seed: int,
        samples_per_epoch: int | None = None,
        reshuffle_each_epoch: bool = True,
    ) -> None:
        self.groups = [np.flatnonzero(ticker_codes == code) for code in np.unique(ticker_codes)]
        self.batch_size = batch_size
        self.seed = seed
        self.samples_per_epoch = samples_per_epoch or len(ticker_codes)
        self.reshuffle_each_epoch = reshuffle_each_epoch
        self.epoch = 0

    def __len__(self) -> int:
        return math.ceil(self.samples_per_epoch / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + (self.epoch if self.reshuffle_each_epoch else 0))
        if self.reshuffle_each_epoch:
            self.epoch += 1
        remaining = self.samples_per_epoch
        while remaining:
            size = min(self.batch_size, remaining)
            entity_choices = rng.integers(0, len(self.groups), size=size)
            batch = np.empty(size, dtype=np.int64)
            for entity in np.unique(entity_choices):
                positions = np.flatnonzero(entity_choices == entity)
                group = self.groups[int(entity)]
                batch[positions] = group[rng.integers(0, len(group), size=len(positions))]
            yield batch.tolist()
            remaining -= size


class DateGroupedBatchSampler(BatchSampler):
    """Sample multiple stocks from the same dates for cross-sectional objectives.

    Rows that have no observed feature are excluded. Dates are sampled uniformly,
    and stocks are sampled without replacement whenever a date has enough rows.
    """

    def __init__(
        self,
        date_codes: np.ndarray,
        available_rows: np.ndarray,
        *,
        batch_size: int,
        dates_per_batch: int,
        seed: int,
        samples_per_epoch: int | None = None,
        reshuffle_each_epoch: bool = True,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not 1 < dates_per_batch <= batch_size:
            raise ValueError("dates_per_batch must be between 2 and batch_size")
        if len(date_codes) != len(available_rows):
            raise ValueError("date_codes and available_rows must align")
        self.groups = [
            np.flatnonzero((date_codes == code) & available_rows) for code in np.unique(date_codes)
        ]
        self.groups = [group for group in self.groups if len(group) >= 2]
        if not self.groups:
            raise ValueError("no dates contain at least two available stock rows")
        self.batch_size = batch_size
        self.dates_per_batch = min(dates_per_batch, len(self.groups))
        self.seed = seed
        self.samples_per_epoch = samples_per_epoch or int(available_rows.sum())
        self.reshuffle_each_epoch = reshuffle_each_epoch
        self.epoch = 0

    def __len__(self) -> int:
        return math.ceil(self.samples_per_epoch / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + (self.epoch if self.reshuffle_each_epoch else 0))
        if self.reshuffle_each_epoch:
            self.epoch += 1
        date_order = rng.permutation(len(self.groups))
        date_cursor = 0
        remaining = self.samples_per_epoch
        while remaining:
            size = min(self.batch_size, remaining)
            if size == 1:
                size = 2
            group_count = min(self.dates_per_batch, max(1, size // 2))
            if date_cursor + group_count > len(date_order):
                date_order = rng.permutation(len(self.groups))
                date_cursor = 0
            chosen_dates = date_order[date_cursor : date_cursor + group_count]
            date_cursor += group_count
            base, extra = divmod(size, group_count)
            parts: list[np.ndarray] = []
            for offset, group_index in enumerate(chosen_dates):
                count = base + (1 if offset < extra else 0)
                group = self.groups[int(group_index)]
                if count <= len(group):
                    sampled = rng.choice(group, size=count, replace=False)
                else:
                    # Cover every available company before drawing any extra
                    # rows. This keeps the sampled same-date center close to a
                    # full cross-section instead of an IID bootstrap center.
                    rounds, remainder = divmod(count, len(group))
                    chunks = [rng.permutation(group) for _ in range(rounds)]
                    if remainder:
                        chunks.append(rng.choice(group, size=remainder, replace=False))
                    sampled = np.concatenate(chunks)
                parts.append(sampled)
            batch = np.concatenate(parts)
            # Keep same-date rows contiguous for transparent residual diagnostics,
            # while randomizing the order of date groups each batch.
            yield batch.tolist()
            remaining -= size


class EventBalancedBatchSampler(BatchSampler):
    """Retain ordinary sessions while representing sparse declared events."""

    def __init__(
        self,
        event_rows: np.ndarray,
        *,
        batch_size: int,
        event_fraction: float,
        seed: int,
        samples_per_epoch: int,
    ) -> None:
        if not 0.0 <= event_fraction < 1.0:
            raise ValueError("event_fraction must be in [0, 1)")
        self.events = np.flatnonzero(event_rows)
        self.ordinary = np.flatnonzero(~event_rows)
        self.batch_size = batch_size
        self.event_fraction = event_fraction if len(self.events) else 0.0
        self.seed = seed
        self.samples_per_epoch = samples_per_epoch
        self.epoch = 0

    def __len__(self) -> int:
        return math.ceil(self.samples_per_epoch / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        remaining = self.samples_per_epoch
        while remaining:
            size = min(self.batch_size, remaining)
            event_count = min(size, round(size * self.event_fraction))
            ordinary_count = size - event_count
            parts = [rng.choice(self.ordinary, size=ordinary_count, replace=True)]
            if event_count:
                parts.append(rng.choice(self.events, size=event_count, replace=True))
            batch = np.concatenate(parts)
            rng.shuffle(batch)
            yield batch.tolist()
            remaining -= size
