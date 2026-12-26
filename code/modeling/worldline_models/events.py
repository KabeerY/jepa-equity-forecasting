from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from worldline_models.data import FeatureStore
from worldline_models.graph import RelationEdges
from worldline_models.relations import sector_relation, trailing_correlation_relations


@dataclass(slots=True)
class EventWindow:
    event_date: str
    tickers: tuple[str, ...]
    pre_stock_values: torch.Tensor
    pre_stock_missing: torch.Tensor
    pre_node_observed: torch.Tensor
    context_values: torch.Tensor
    context_missing: torch.Tensor
    event_context_values: torch.Tensor
    event_context_missing: torch.Tensor
    post_stock_values: torch.Tensor
    post_stock_missing: torch.Tensor
    post_node_observed: torch.Tensor
    relations_by_time: list[dict[str, RelationEdges]]
    universe_mode: str
    research_ready: bool


def _allowed_history_splits(split: str) -> tuple[str, ...]:
    if split == "train":
        return ("warmup", "train")
    if split == "validation":
        return ("warmup", "train", "validation")
    if split == "test":
        return ("warmup", "train", "validation", "test")
    raise ValueError("event split must be train, validation, or test")


class EventWindowDataset(Dataset[EventWindow]):
    """Leakage-aware FOMC windows over the frozen Layer-2 feature store.

    The current store contains today's 503 entities, so this class labels every window as a
    prototype until a dated membership/delisting mask is supplied in a new dataset version.
    """

    def __init__(
        self,
        store: FeatureStore,
        *,
        split: str,
        lookback: int = 60,
        horizons: int = 6,
        correlation_lookback: int = 60,
        correlation_minimum_history: int = 40,
        correlation_topk: int = 16,
        sector_ids: torch.Tensor | None = None,
        build_relations: bool = True,
        allow_test: bool = False,
    ) -> None:
        if split == "test" and not allow_test:
            raise PermissionError("the final event test split is locked")
        if lookback < 2 or horizons < 1 or correlation_lookback < 2:
            raise ValueError("event-window lengths are invalid")
        self.store = store
        self.split = split
        self.lookback = lookback
        self.horizons = horizons
        self.correlation_lookback = correlation_lookback
        self.correlation_minimum_history = correlation_minimum_history
        self.correlation_topk = correlation_topk
        self.sector_ids = sector_ids
        self.build_relations = build_relations
        self.stock_ontology = store.ontology("stock")
        self.context_ontology = store.ontology("context")
        split_manifest = json.loads(store.split_manifest_path.read_text())
        self.tickers = tuple(split_manifest["stock_entity_order"])
        if sector_ids is not None and sector_ids.shape != (len(self.tickers),):
            raise ValueError("sector_ids must align with the frozen stock_entity_order")
        self.history_splits = _allowed_history_splits(split)
        self._load_context()
        relation_prefix = correlation_lookback - 1 if build_relations else 0
        minimum_prefix = lookback + relation_prefix
        event_index = self.context_ontology.feature_index("event_present")
        candidates = np.flatnonzero(
            (self.context_splits == split) & (self.context_values[:, event_index] > 0)
        )
        valid_events: list[int] = []
        for position in candidates:
            if position < minimum_prefix or position + horizons > len(self.context_dates):
                continue
            if not np.all(self.context_splits[position : position + horizons] == split):
                continue
            valid_events.append(int(position))
        self.event_positions = np.asarray(valid_events, dtype=np.int64)
        if not len(self.event_positions):
            raise ValueError(f"no complete event windows for split={split}")
        self._stock_loaded = False

    def _load_context(self) -> None:
        identity = ["date", "split"]
        filters = [("split", "in", list(self.history_splits))]
        values = pq.read_table(
            self.store.root / "context_values.parquet",
            columns=[*identity, *self.context_ontology.names],
            filters=filters,
        )
        missing = pq.read_table(
            self.store.root / "context_missing_mask.parquet",
            columns=[*identity, *self.context_ontology.names],
            filters=filters,
        )
        for key in identity:
            if not pc.all(pc.equal(values[key], missing[key])).as_py():
                raise ValueError(f"context values and missingness disagree on {key}")
        dates = values["date"].to_numpy(zero_copy_only=False).astype("datetime64[ns]")
        order = np.argsort(dates)
        self.context_dates = dates[order]
        self.context_splits = np.asarray(values["split"].to_pylist(), dtype=object)[order]
        self.context_values = np.column_stack(
            [values[name].to_numpy(zero_copy_only=False) for name in self.context_ontology.names]
        ).astype(np.float32, copy=False)[order]
        self.context_missing = np.column_stack(
            [missing[name].to_numpy(zero_copy_only=False) for name in self.context_ontology.names]
        ).astype(np.bool_, copy=False)[order]

    def _load_stock(self) -> None:
        if self._stock_loaded:
            return
        identity = ["date", "ticker", "split"]
        filters = [("split", "in", list(self.history_splits))]
        values = pq.read_table(
            self.store.root / "stock_values.parquet",
            columns=[*identity, *self.stock_ontology.names],
            filters=filters,
        )
        missing = pq.read_table(
            self.store.root / "stock_missing_mask.parquet",
            columns=[*identity, *self.stock_ontology.names],
            filters=filters,
        )
        for key in identity:
            if not pc.all(pc.equal(values[key], missing[key])).as_py():
                raise ValueError(f"stock values and missingness disagree on {key}")
        self.stock_dates = values["date"].to_numpy(zero_copy_only=False).astype("datetime64[ns]")
        codes = pc.index_in(values["ticker"], value_set=pa.array(self.tickers)).to_numpy(
            zero_copy_only=False
        )
        if np.any(codes < 0) or np.any(np.diff(codes) < 0):
            raise ValueError("stock rows do not follow the frozen entity order")
        node_codes = np.arange(len(self.tickers))
        self.stock_starts = np.searchsorted(codes, node_codes, side="left")
        self.stock_ends = np.searchsorted(codes, node_codes, side="right")
        self.stock_values = np.column_stack(
            [values[name].to_numpy(zero_copy_only=False) for name in self.stock_ontology.names]
        ).astype(np.float32, copy=False)
        self.stock_missing = np.column_stack(
            [missing[name].to_numpy(zero_copy_only=False) for name in self.stock_ontology.names]
        ).astype(np.bool_, copy=False)
        self._stock_loaded = True

    def _materialize_stock_dates(
        self, dates: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._load_stock()
        time = len(dates)
        nodes = len(self.tickers)
        features = self.stock_ontology.feature_count
        panel = np.zeros((time, nodes, features), dtype=np.float32)
        missing = np.ones((time, nodes, features), dtype=np.bool_)
        observed = np.zeros((time, nodes), dtype=np.bool_)
        for node, (start, end) in enumerate(zip(self.stock_starts, self.stock_ends, strict=True)):
            if start == end:
                continue
            available_dates = self.stock_dates[start:end]
            positions = np.searchsorted(available_dates, dates)
            within = positions < len(available_dates)
            exact = np.zeros(time, dtype=np.bool_)
            exact[within] = available_dates[positions[within]] == dates[within]
            if not exact.any():
                continue
            rows = start + positions[exact]
            panel[exact, node] = self.stock_values[rows]
            missing[exact, node] = self.stock_missing[rows]
            observed[exact, node] = True
        return panel, missing, observed

    def __len__(self) -> int:
        return len(self.event_positions)

    def __getitem__(self, index: int) -> EventWindow:
        event_position = int(self.event_positions[index])
        extended_start = event_position - self.lookback - self.correlation_lookback + 1
        extended_dates = self.context_dates[extended_start:event_position]
        stock_values, stock_missing, node_observed = self._materialize_stock_dates(extended_dates)
        pre_stock_values = stock_values[-self.lookback :]
        pre_stock_missing = stock_missing[-self.lookback :]
        pre_node_observed = node_observed[-self.lookback :]
        target_dates = self.context_dates[event_position : event_position + self.horizons]
        post_values, post_missing, post_observed = self._materialize_stock_dates(target_dates)
        context_start = event_position - self.lookback
        context_values = self.context_values[context_start:event_position]
        context_missing = self.context_missing[context_start:event_position]

        event_values = self.context_values[event_position - 1].copy()
        event_missing = self.context_missing[event_position - 1].copy()
        event_indices = self.context_ontology.family_to_indices["event_impulse"]
        event_values[list(event_indices)] = self.context_values[event_position, list(event_indices)]
        event_missing[list(event_indices)] = self.context_missing[
            event_position, list(event_indices)
        ]

        relations_by_time: list[dict[str, RelationEdges]] = []
        if self.build_relations:
            return_index = self.stock_ontology.feature_index("log_return_1d")
            offset = self.correlation_lookback - 1
            for time_index in range(self.lookback):
                end = offset + time_index + 1
                start = end - self.correlation_lookback
                returns = torch.from_numpy(stock_values[start:end, :, return_index])
                returns_observed = torch.from_numpy(
                    node_observed[start:end] & ~stock_missing[start:end, :, return_index]
                )
                relations = trailing_correlation_relations(
                    returns,
                    returns_observed,
                    topk=self.correlation_topk,
                    minimum_history=self.correlation_minimum_history,
                )
                if self.sector_ids is not None:
                    relations["sector"] = sector_relation(
                        self.sector_ids,
                        available=torch.from_numpy(pre_node_observed[time_index]),
                    )
                relations_by_time.append(relations)
        else:
            relations_by_time = [{} for _ in range(self.lookback)]

        return EventWindow(
            event_date=str(self.context_dates[event_position].astype("datetime64[D]")),
            tickers=self.tickers,
            pre_stock_values=torch.from_numpy(pre_stock_values.copy()),
            pre_stock_missing=torch.from_numpy(pre_stock_missing.copy()),
            pre_node_observed=torch.from_numpy(pre_node_observed.copy()),
            context_values=torch.from_numpy(context_values.copy()),
            context_missing=torch.from_numpy(context_missing.copy()),
            event_context_values=torch.from_numpy(event_values),
            event_context_missing=torch.from_numpy(event_missing),
            post_stock_values=torch.from_numpy(post_values),
            post_stock_missing=torch.from_numpy(post_missing),
            post_node_observed=torch.from_numpy(post_observed),
            relations_by_time=relations_by_time,
            universe_mode="current_constituent_prototype",
            research_ready=False,
        )
