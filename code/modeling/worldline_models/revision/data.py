from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def object_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_config(config: dict) -> None:
    if config["revision_lag_sessions"] != 1:
        raise ValueError("This experiment requires exactly one session before revision")
    if config["history_sessions"] < 2 or config["target_sessions"] < 1:
        raise ValueError("History must have at least two sessions and horizon must be positive")
    target, update = config["target_assets"], config["update_assets"]
    if not target or not update or len(set(target + update)) != len(target + update):
        raise ValueError("Targets and update assets must be nonempty, unique, and disjoint")
    if not set(config["level_assets"]).issubset(set(update)):
        raise ValueError("Level inputs must be update assets")
    if set(config["splits"]) != {"fit", "selection", "calibration", "diagnostic"}:
        raise ValueError("Exactly fit, selection, calibration, diagnostic splits are required")
    previous_end = pd.Timestamp.min
    for name in ("fit", "selection", "calibration", "diagnostic"):
        start, end = map(pd.Timestamp, config["splits"][name])
        if start > end or start <= previous_end:
            raise ValueError("Splits must be disjoint and chronologically ordered")
        previous_end = end
    if config["issue_timezone"] != "America/New_York":
        raise ValueError("This experiment's daily availability assumption uses New York time")


@dataclass
class RevisionData:
    config: dict
    sessions: pd.DatetimeIndex
    values: np.ndarray
    observed: np.ndarray
    origins: np.ndarray
    updates: np.ndarray
    update_observed: np.ndarray
    targets: np.ndarray
    future_variance: np.ndarray
    rows: pd.DataFrame
    audit: dict

    def history(self, ids: np.ndarray, length: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Read pre-cutoff observations only; shorter histories keep identical origin support."""
        length = self.config["history_sessions"] if length is None else length
        if not 1 <= length <= self.config["history_sessions"]:
            raise ValueError("Requested history exceeds frozen support")
        indices = self.origins[np.asarray(ids)][:, None] + np.arange(1 - length, 1)
        return self.values[indices], self.observed[indices]

    def split_ids(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.rows["split"].to_numpy() == split)


def build_data(frame: pd.DataFrame, config: dict) -> RevisionData:
    validate_config(config)
    target_assets = config["target_assets"]
    assets = target_assets + config["update_assets"]
    required = {"ticker", "date", "adj_close"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing columns: {required - set(frame.columns)}")
    frame = frame.loc[frame.ticker.isin(assets)].copy()
    frame["date"] = pd.to_datetime(frame.date)
    if frame.date.dt.tz is not None or not frame.date.equals(frame.date.dt.normalize()):
        raise ValueError("Source dates must be timezone-naive session labels at midnight")
    if frame.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate ticker/session rows")
    if set(assets) - set(frame.ticker):
        raise ValueError(f"Missing required series: {set(assets) - set(frame.ticker)}")
    cutoff = pd.Timestamp(config["snapshot_cutoff"])
    cal = xcals.get_calendar(config["calendar"], start=config["calendar_start"], end=cutoff)
    sessions = cal.sessions[
        (cal.sessions >= pd.Timestamp(config["calendar_start"])) & (cal.sessions <= cutoff)
    ].tz_localize(None)
    excluded = frame.loc[~frame.date.isin(sessions), ["ticker", "date"]]
    frame = frame.loc[frame.date.isin(sessions)]
    prices = frame.pivot(index="date", columns="ticker", values="adj_close").reindex(
        index=sessions, columns=assets
    )
    price_array = prices.to_numpy(dtype=np.float64)
    if ((price_array <= 0) & np.isfinite(price_array)).any():
        raise ValueError("Nonpositive adjusted prices; investigate the source")
    good = np.isfinite(price_array) & (price_array > 0)
    logs = np.full_like(price_array, np.nan)
    np.log(price_array, out=logs, where=good)
    changes = np.full_like(price_array, np.nan)
    changes[1:] = logs[1:] - logs[:-1]
    level_ids = [assets.index(asset) for asset in config["level_assets"]]
    panel = np.concatenate([changes, logs[:, level_ids]], axis=1)
    observed = np.isfinite(panel)
    values = np.where(observed, panel, 0).astype(np.float32)
    history, horizon = config["history_sessions"], config["target_sessions"]
    n_assets = len(target_assets)
    rows, origins, targets, variances = [], [], [], []
    exclusions: dict[str, int] = {}

    def reject(reason: str) -> None:
        exclusions[reason] = exclusions.get(reason, 0) + 1

    for i, session in enumerate(sessions):
        split = next(
            (
                name
                for name, (start, end) in config["splits"].items()
                if pd.Timestamp(start) <= session <= pd.Timestamp(end)
            ),
            None,
        )
        if split is None:
            reject("outside_study_splits")
            continue
        end_i = i + 1 + horizon
        if i < history:
            reject("insufficient_history")
            continue
        if end_i >= len(sessions):
            reject("unmatured_at_snapshot")
            continue
        if sessions[end_i] > pd.Timestamp(config["splits"][split][1]):
            reject(f"{split}_boundary_maturity_purge")
            continue
        if not observed[i - history + 1 : i + 1, :n_assets].all():
            reject("missing_target_asset_history")
            continue
        if not good[i + 1 : end_i + 1, :n_assets].all():
            reject("missing_future_target_prices")
            continue
        issue = (
            (session + pd.Timedelta(config["issue_time_local"] + ":00"))
            .tz_localize(config["issue_timezone"])
            .tz_convert("UTC")
        )
        revision = sessions[i + 1] + pd.Timedelta(config["issue_time_local"] + ":00")
        revision = revision.tz_localize(config["issue_timezone"]).tz_convert("UTC")
        initial_close = cal.session_close(session)
        revision_close = cal.session_close(sessions[i + 1])
        if issue <= initial_close or revision <= revision_close:
            raise ValueError("Issue times must follow each session's actual exchange close")
        rows.append(
            {
                "session": session,
                "origin_index": i,
                "split": split,
                "history_start": sessions[i - history + 1],
                "update_session": sessions[i + 1],
                "target_start": sessions[i + 1],
                "target_end": sessions[end_i],
                "initial_issue_utc": issue,
                "revision_issue_utc": revision,
                "initial_close_utc": initial_close,
                "revision_close_utc": revision_close,
            }
        )
        origins.append(i)
        targets.append(price_array[end_i, :n_assets] / price_array[i + 1, :n_assets] - 1)
        variances.append(np.square(changes[i + 2 : end_i + 1, :n_assets]).sum(axis=0))
    if not origins:
        raise ValueError("No eligible origins under the frozen support contract")
    origin_array = np.asarray(origins, dtype=np.int64)
    update_panel = changes[origin_array + 1, n_assets : len(assets)]
    update_mask = np.isfinite(update_panel)
    audit = {
        "calendar_package": f"exchange-calendars=={version('exchange-calendars')}",
        "calendar_sessions": len(sessions),
        "eligible_origins": len(rows),
        "excluded_origins": exclusions,
        "split_counts": pd.DataFrame(rows).groupby("split").size().to_dict(),
        "missing_price_sessions": {a: int((~good[:, j]).sum()) for j, a in enumerate(assets)},
        "excluded_source_rows": [
            {
                "ticker": row.ticker,
                "date": str(row.date.date()),
                "reason": "after_snapshot" if row.date > cutoff else "outside_calendar",
            }
            for row in excluded.itertuples()
        ],
        "observation_names": [f"log_change:{a}" for a in assets]
        + [f"log_level:{a}" for a in config["level_assets"]],
        "update_names": [f"log_change:{a}" for a in config["update_assets"]],
        "retrieved_at_range": (
            [str(frame.retrieved_at.min()), str(frame.retrieved_at.max())]
            if "retrieved_at" in frame
            else None
        ),
        "limitations": config.get("limitations", []),
        "calibration_scored": False,
    }
    return RevisionData(
        config,
        sessions,
        values,
        observed,
        origin_array,
        np.where(update_mask, update_panel, 0).astype(np.float32),
        update_mask,
        np.asarray(targets),
        np.asarray(variances),
        pd.DataFrame(rows),
        audit,
    )


def prepare(config_path: Path, project_root: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    source = project_root / config["source"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite prepared data: {output}")
    source_digest = file_hash(source)
    data = build_data(pd.read_parquet(source), config)
    if file_hash(source) != source_digest:
        raise RuntimeError("Source changed during preparation")
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "arrays.npz",
        sessions=data.sessions.asi8,
        values=data.values,
        observed=data.observed,
        origins=data.origins,
        updates=data.updates,
        update_observed=data.update_observed,
        targets=data.targets,
        future_variance=data.future_variance,
    )
    data.rows.to_parquet(output / "origins.parquet", index=False)
    write_json(output / "protocol.json", config)
    manifest = {
        "schema_version": 1,
        "source": str(source.resolve()),
        "source_sha256": source_digest,
        "protocol_sha256": object_hash(config),
        "builder_sha256": file_hash(Path(__file__)),
        "arrays_sha256": file_hash(output / "arrays.npz"),
        "origins_sha256": file_hash(output / "origins.parquet"),
        "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "audit": data.audit,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def load_data(root: Path) -> RevisionData:
    manifest = json.loads((root / "manifest.json").read_text())
    config = json.loads((root / "protocol.json").read_text())
    validate_config(config)
    for filename, key in (("arrays.npz", "arrays_sha256"), ("origins.parquet", "origins_sha256")):
        if file_hash(root / filename) != manifest[key]:
            raise ValueError(f"Prepared dataset hash mismatch: {filename}")
    if object_hash(config) != manifest["protocol_sha256"]:
        raise ValueError("Prepared protocol hash mismatch")
    with np.load(root / "arrays.npz", allow_pickle=False) as arrays:
        payload = {k: arrays[k] for k in arrays.files}
    return RevisionData(
        config,
        pd.DatetimeIndex(payload.pop("sessions")),
        rows=pd.read_parquet(root / "origins.parquet"),
        audit=manifest["audit"],
        **payload,
    )
