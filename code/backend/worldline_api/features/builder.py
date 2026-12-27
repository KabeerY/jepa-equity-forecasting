from __future__ import annotations

import gc
import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from worldline_api.features.context import build_context_features
from worldline_api.features.normalization import normalize_features
from worldline_api.features.stock import build_stock_features
from worldline_api.features.types import FeatureSpec
from worldline_api.settings import Settings
from worldline_api.storage import (
    read_json,
    sha256_file,
    utc_now_iso,
    write_json_atomic,
    write_parquet_atomic,
)

IDENTITY_STOCK = ["date", "ticker", "split"]
IDENTITY_CONTEXT = ["date", "split"]


def _split_labels(dates: pd.Series, split_config: dict[str, Any]) -> pd.Series:
    timestamps = pd.to_datetime(dates, errors="coerce")
    labels = pd.Series("outside", index=dates.index, dtype="object")
    for name in ("warmup", "train", "validation", "test"):
        definition = split_config[name]
        start = pd.Timestamp(definition["start"])
        end_value = definition["end"]
        end = (
            timestamps.max()
            if end_value == "latest_complete_stock_session"
            else pd.Timestamp(end_value)
        )
        labels.loc[timestamps.between(start, end, inclusive="both")] = name
    return labels


def _latest_complete_session(
    stock_prices: pd.DataFrame,
    *,
    universe_size: int,
    minimum_fraction: float,
) -> tuple[date, dict[str, Any]]:
    dates = pd.to_datetime(stock_prices["date"], errors="coerce")
    coverage = (
        stock_prices.assign(_date=dates)
        .dropna(subset=["_date"])
        .groupby("_date")["ticker"]
        .nunique()
        .sort_index()
    )
    minimum_entities = int(np.ceil(universe_size * minimum_fraction))
    complete = coverage[coverage >= minimum_entities]
    if complete.empty:
        raise ValueError(
            f"no stock session reaches the required {minimum_entities}/{universe_size} coverage"
        )
    latest = complete.index.max().date()
    observed_latest = coverage.index.max().date()
    return latest, {
        "minimum_fraction": minimum_fraction,
        "minimum_entities": minimum_entities,
        "latest_complete_session": latest.isoformat(),
        "latest_observed_date": observed_latest.isoformat(),
        "latest_observed_date_entities": int(coverage.iloc[-1]),
        "trailing_partial_date_excluded": observed_latest > latest,
    }


def _source_descriptor(path: Path, frame: pd.DataFrame) -> dict[str, Any]:
    descriptor: dict[str, Any] = {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "rows": int(len(frame)),
        "columns": list(frame.columns),
    }
    for candidate in ("date", "event_date", "filed_at"):
        if candidate in frame and not frame.empty:
            values = pd.to_datetime(frame[candidate], errors="coerce").dropna()
            if not values.empty:
                descriptor["time_column"] = candidate
                descriptor["time_min"] = values.min().isoformat()
                descriptor["time_max"] = values.max().isoformat()
                break
    if "retrieved_at" in frame and not frame.empty:
        retrieved = pd.to_datetime(frame["retrieved_at"], utc=True, errors="coerce").dropna()
        if not retrieved.empty:
            descriptor["retrieved_at_min"] = retrieved.min().isoformat()
            descriptor["retrieved_at_max"] = retrieved.max().isoformat()
    return descriptor


def _validate_matrix(
    values: pd.DataFrame,
    missing: pd.DataFrame,
    *,
    identity_columns: list[str],
    specs: list[FeatureSpec],
    clip: float | None = None,
) -> dict[str, Any]:
    feature_names = [spec.name for spec in specs]
    key_columns = [column for column in identity_columns if column != "split"]
    if values.duplicated(key_columns).any():
        raise ValueError(f"duplicate feature-store keys: {key_columns}")
    if len(values) != len(missing):
        raise ValueError("value and missing-mask row counts differ")
    if values[identity_columns].astype(str).ne(missing[identity_columns].astype(str)).any().any():
        raise ValueError("value and missing-mask identities differ")
    if list(values[feature_names].columns) != list(missing[feature_names].columns):
        raise ValueError("value and missing-mask feature orders differ")

    missing_total = 0
    observed_total = 0
    missing_rates: dict[str, float] = {}
    clipped_rates: dict[str, float] = {}
    maximum_absolute_value = 0.0
    for name in feature_names:
        mask = missing[name].astype(bool)
        feature_values = pd.to_numeric(values[name], errors="coerce")
        if not np.isfinite(feature_values.to_numpy()).all():
            raise ValueError(f"non-finite normalized values in {name}")
        if not feature_values.loc[mask].eq(0.0).all():
            raise ValueError(f"missing normalized values are not zero-filled under mask: {name}")
        missing_count = int(mask.sum())
        missing_total += missing_count
        observed_total += int((~mask).sum())
        missing_rates[name] = missing_count / max(len(values), 1)
        maximum_absolute_value = max(
            maximum_absolute_value,
            float(feature_values.abs().max()),
        )
        if clip is not None:
            clipped_rates[name] = float(feature_values.abs().ge(clip - 1e-6).mean())

    return {
        "rows": int(len(values)),
        "features": len(feature_names),
        "missing_cells": missing_total,
        "observed_cells": observed_total,
        "overall_missing_rate": missing_total / max(missing_total + observed_total, 1),
        "maximum_absolute_value": maximum_absolute_value,
        "highest_missing_features": dict(
            sorted(missing_rates.items(), key=lambda item: item[1], reverse=True)[:15]
        ),
        "highest_clipped_features": dict(
            sorted(clipped_rates.items(), key=lambda item: item[1], reverse=True)[:15]
        ),
        "split_rows": {key: int(value) for key, value in values["split"].value_counts().items()},
    }


def _artifact_descriptor(path: Path, *, rows: int | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }
    if rows is not None:
        payload["rows"] = rows
    return payload


class FeatureStoreBuilder:
    """Build the frozen, model-facing Layer 2 store from canonical inputs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.config_path = settings.project_root / "config" / "feature_store.json"

    def _load_config(self) -> dict[str, Any]:
        if not self.config_path.exists():
            raise FileNotFoundError(f"feature-store config is missing: {self.config_path}")
        with self.config_path.open(encoding="utf-8") as handle:
            return json.load(handle)

    def build(
        self,
        *,
        requested_as_of: date | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        config = self._load_config()
        source_paths = {
            name: self.settings.project_root / relative
            for name, relative in config["sources"].items()
        }
        required = ("stock_prices", "market_prices", "universe")
        for name in required:
            if not source_paths[name].exists():
                raise FileNotFoundError(f"required feature source is missing: {source_paths[name]}")

        frames = {
            name: pd.read_parquet(path) if path.exists() else pd.DataFrame()
            for name, path in source_paths.items()
        }
        universe_size = int(frames["universe"]["ticker"].nunique())
        latest_stock_session, completeness_audit = _latest_complete_session(
            frames["stock_prices"],
            universe_size=universe_size,
            minimum_fraction=float(config["complete_session_min_entity_fraction"]),
        )
        as_of = (
            min(requested_as_of, latest_stock_session) if requested_as_of else latest_stock_session
        )
        dataset_version = f"{config['dataset_id']}_{as_of.isoformat()}"
        output_dir = self.settings.feature_store_dir / dataset_version
        manifest_path = self.settings.manifest_dir / "feature_store" / f"{dataset_version}.json"
        latest_manifest_path = self.settings.manifest_dir / "feature_store" / "latest.json"
        if manifest_path.exists() and not force:
            existing = read_json(manifest_path)
            if existing and existing.get("status") == "complete":
                return existing
        output_dir.mkdir(parents=True, exist_ok=True)

        source_descriptors = {
            name: _source_descriptor(source_paths[name], frame)
            for name, frame in frames.items()
            if source_paths[name].exists()
        }

        stock_result = build_stock_features(
            frames["stock_prices"],
            frames["market_prices"],
            frames["fundamentals"],
            frames["universe"],
            as_of=as_of,
            config=config["stock"],
        )
        stock_raw = stock_result.frame
        stock_raw = stock_raw[
            pd.to_datetime(stock_raw["date"]).ge(pd.Timestamp(config["warmup_start"]))
        ].reset_index(drop=True)
        stock_raw["split"] = _split_labels(stock_raw["date"], config["splits"])
        if stock_raw["split"].eq("outside").any():
            raise ValueError("stock feature rows fall outside the frozen chronological split")
        stock_availability = stock_result.availability.copy()
        stock_availability = stock_availability[
            pd.to_datetime(stock_availability["date"]).ge(pd.Timestamp(config["warmup_start"]))
        ].reset_index(drop=True)
        stock_availability["split"] = _split_labels(stock_availability["date"], config["splits"])
        if not stock_raw[["date", "ticker", "split"]].equals(
            stock_availability[["date", "ticker", "split"]]
        ):
            raise ValueError("stock feature and availability identities differ")
        fund_available = pd.to_datetime(
            stock_availability["fund_conservative_available_date"], errors="coerce"
        )
        if (
            fund_available.notna() & fund_available.gt(pd.to_datetime(stock_availability["date"]))
        ).any():
            raise ValueError("a fundamental state appears before its conservative availability")
        stock_train = stock_raw["split"].eq("train")
        stock_normalized = normalize_features(
            stock_raw,
            stock_result.specs,
            train_rows=stock_train,
            clip=float(config["normalization"]["clip"]),
        )
        stock_values = pd.concat([stock_raw[IDENTITY_STOCK], stock_normalized.values], axis=1)
        stock_missing = pd.concat([stock_raw[IDENTITY_STOCK], stock_normalized.missing], axis=1)
        breadth_input = stock_raw[["date", "log_return_1d", "relative_dollar_volume_20d"]].copy()

        stock_values_path = output_dir / "stock_values.parquet"
        stock_missing_path = output_dir / "stock_missing_mask.parquet"
        stock_normalizer_path = output_dir / "stock_normalization.json"
        stock_availability_path = output_dir / "stock_availability.parquet"
        write_parquet_atomic(stock_values, stock_values_path)
        write_parquet_atomic(stock_missing, stock_missing_path)
        write_parquet_atomic(stock_availability, stock_availability_path)
        write_json_atomic(
            stock_normalizer_path,
            {
                "schema_version": 1,
                "dataset_version": dataset_version,
                "fit_split": "train",
                "fit_start": config["splits"]["train"]["start"],
                "fit_end": config["splits"]["train"]["end"],
                "method": config["normalization"]["method"],
                "statistics": stock_normalized.statistics,
            },
        )
        stock_validation = _validate_matrix(
            stock_values,
            stock_missing,
            identity_columns=IDENTITY_STOCK,
            specs=stock_result.specs,
            clip=float(config["normalization"]["clip"]),
        )
        del stock_values, stock_missing, stock_normalized, stock_raw
        gc.collect()

        context_result = build_context_features(
            frames["market_prices"],
            frames["macro_context"],
            frames["events"],
            breadth_input,
            as_of=as_of,
            config=config["context"],
            universe_size=universe_size,
        )
        context_raw = context_result.frame
        context_raw = context_raw[
            pd.to_datetime(context_raw["date"]).ge(pd.Timestamp(config["warmup_start"]))
        ].reset_index(drop=True)
        context_raw["split"] = _split_labels(context_raw["date"], config["splits"])
        if context_raw["split"].eq("outside").any():
            raise ValueError("context feature rows fall outside the frozen chronological split")
        context_availability = context_result.availability.copy()
        context_availability = context_availability[
            pd.to_datetime(context_availability["date"]).ge(pd.Timestamp(config["warmup_start"]))
        ].reset_index(drop=True)
        context_availability["split"] = _split_labels(
            context_availability["date"], config["splits"]
        )
        if not context_raw[["date", "split"]].equals(context_availability[["date", "split"]]):
            raise ValueError("context feature and availability identities differ")
        cutoff = pd.to_datetime(context_availability["decision_cutoff"], utc=True)
        availability_columns = [
            column for column in context_availability if column.endswith("_available_at")
        ]
        for column in availability_columns:
            available_at = pd.to_datetime(context_availability[column], utc=True)
            if (available_at.notna() & available_at.gt(cutoff)).any():
                raise ValueError(f"{column} exceeds the session decision cutoff")
        context_train = context_raw["split"].eq("train")
        context_normalized = normalize_features(
            context_raw,
            context_result.specs,
            train_rows=context_train,
            clip=float(config["normalization"]["clip"]),
            event_rows=context_raw["event_present"].eq(1.0),
        )
        context_values = pd.concat(
            [context_raw[IDENTITY_CONTEXT], context_normalized.values], axis=1
        )
        context_missing = pd.concat(
            [context_raw[IDENTITY_CONTEXT], context_normalized.missing], axis=1
        )
        context_values_path = output_dir / "context_values.parquet"
        context_missing_path = output_dir / "context_missing_mask.parquet"
        context_normalizer_path = output_dir / "context_normalization.json"
        context_availability_path = output_dir / "context_availability.parquet"
        write_parquet_atomic(context_values, context_values_path)
        write_parquet_atomic(context_missing, context_missing_path)
        write_parquet_atomic(context_availability, context_availability_path)
        write_json_atomic(
            context_normalizer_path,
            {
                "schema_version": 1,
                "dataset_version": dataset_version,
                "fit_split": "train",
                "fit_start": config["splits"]["train"]["start"],
                "fit_end": config["splits"]["train"]["end"],
                "method": config["normalization"]["method"],
                "event_features_fit_on": "training event sessions only",
                "statistics": context_normalized.statistics,
            },
        )
        context_validation = _validate_matrix(
            context_values,
            context_missing,
            identity_columns=IDENTITY_CONTEXT,
            specs=context_result.specs,
            clip=float(config["normalization"]["clip"]),
        )

        prices = frames["stock_prices"].copy()
        prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
        prices = prices[prices["date"].dt.date <= as_of]
        entity_availability = (
            prices.groupby("ticker", as_index=False)["date"]
            .agg(
                first_observed_session="min", last_observed_session="max", observed_sessions="size"
            )
            .sort_values("ticker")
            .reset_index(drop=True)
        )
        entity_availability_path = output_dir / "entity_availability.parquet"
        write_parquet_atomic(entity_availability, entity_availability_path)

        registry_path = output_dir / "feature_registry.json"
        registry = {
            "schema_version": 1,
            "dataset_version": dataset_version,
            "stock_feature_order": [spec.name for spec in stock_result.specs],
            "context_feature_order": [spec.name for spec in context_result.specs],
            "stock": [spec.to_dict() for spec in stock_result.specs],
            "context": [spec.to_dict() for spec in context_result.specs],
        }
        write_json_atomic(registry_path, registry)

        split_manifest_path = output_dir / "split_manifest.json"
        split_payload = {
            "schema_version": 1,
            "dataset_version": dataset_version,
            "as_of": as_of.isoformat(),
            "requested_as_of": requested_as_of.isoformat() if requested_as_of else None,
            "latest_complete_stock_session": latest_stock_session.isoformat(),
            "decision_time": config["decision_time"],
            "splits": config["splits"],
            "normalizer_fit_split": "train",
            "stock_entity_order": sorted(frames["universe"]["ticker"].astype(str).unique()),
            "stock_feature_order": registry["stock_feature_order"],
            "context_feature_order": registry["context_feature_order"],
            "storage_layout": {
                "stock": (
                    "observed ticker/session rows only; a model loader may densify "
                    "with an explicit entity mask"
                ),
                "context": "one row per SPY session",
                "missing_mask": (
                    "true means unavailable or undefined; corresponding normalized "
                    "value is zero only after masking"
                ),
                "availability": (
                    "sidecar rows preserve the decision cutoff and source availability "
                    "clocks used by preprocessing"
                ),
            },
        }
        write_json_atomic(split_manifest_path, split_payload)

        output_descriptors = {
            "stock_values": _artifact_descriptor(stock_values_path, rows=stock_validation["rows"]),
            "stock_missing_mask": _artifact_descriptor(
                stock_missing_path, rows=stock_validation["rows"]
            ),
            "stock_normalization": _artifact_descriptor(stock_normalizer_path),
            "stock_availability": _artifact_descriptor(
                stock_availability_path, rows=len(stock_availability)
            ),
            "context_values": _artifact_descriptor(
                context_values_path, rows=context_validation["rows"]
            ),
            "context_missing_mask": _artifact_descriptor(
                context_missing_path, rows=context_validation["rows"]
            ),
            "context_normalization": _artifact_descriptor(context_normalizer_path),
            "context_availability": _artifact_descriptor(
                context_availability_path, rows=len(context_availability)
            ),
            "entity_availability": _artifact_descriptor(
                entity_availability_path, rows=len(entity_availability)
            ),
            "feature_registry": _artifact_descriptor(registry_path),
            "split_manifest": _artifact_descriptor(split_manifest_path),
        }

        stock_family_counts = Counter(spec.family for spec in stock_result.specs)
        context_family_counts = Counter(spec.family for spec in context_result.specs)
        manifest = {
            "schema_version": 1,
            "status": "complete",
            "dataset_version": dataset_version,
            "generated_at": utc_now_iso(),
            "as_of": as_of.isoformat(),
            "requested_as_of": requested_as_of.isoformat() if requested_as_of else None,
            "config": {
                "path": str(self.config_path),
                "sha256": sha256_file(self.config_path),
                "universe_mode": config["universe_mode"],
                "price_basis": config["price_basis"],
                "decision_time": config["decision_time"],
            },
            "sources": source_descriptors,
            "outputs": output_descriptors,
            "features": {
                "stock_count": len(stock_result.specs),
                "context_count": len(context_result.specs),
                "stock_family_counts": dict(sorted(stock_family_counts.items())),
                "context_family_counts": dict(sorted(context_family_counts.items())),
                "operational_values": "signed float32 after train-only robust scaling",
                "missing_value_policy": (
                    "zero only after scaling and always paired with an explicit true mask"
                ),
            },
            "audits": {
                "stock_engineering": stock_result.audit,
                "context_engineering": context_result.audit,
                "stock_matrix": stock_validation,
                "context_matrix": context_validation,
                "unique_stock_keys": True,
                "unique_context_keys": True,
                "chronological_split": True,
                "normalizers_fit_on_train_only": True,
                "pre_price_history_materialized": False,
                "fundamentals_joined_on_public_filing_availability": True,
                "macro_joined_on_available_at": True,
                "events_mapped_by_timestamp_to_decision_cutoff": True,
                "latest_session_completeness": completeness_audit,
                "stock_availability_sidecar_rows": int(len(stock_availability)),
                "context_availability_sidecar_rows": int(len(context_availability)),
            },
            "research_status": {
                "prototype_module_pretraining_ready": True,
                "final_headline_research_ready": False,
                "blocker": (
                    "point-in-time historical membership and delisted outcomes remain unresolved"
                ),
                "survivorship_label": "current-constituent observed-history prototype",
                "macro_revision_label": (
                    "current retrieved history; OFR and some macro series lack "
                    "full real-time vintages"
                ),
            },
        }
        write_json_atomic(manifest_path, manifest)
        latest_payload = {
            "dataset_version": dataset_version,
            "manifest": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "as_of": as_of.isoformat(),
            "updated_at": manifest["generated_at"],
        }
        write_json_atomic(latest_manifest_path, latest_payload)
        return manifest
