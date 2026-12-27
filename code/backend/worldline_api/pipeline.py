from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from worldline_api.sessions import latest_completed_session
from worldline_api.settings import Settings
from worldline_api.snapshot import build_market_snapshot
from worldline_api.sources import (
    MacroContextAdapter,
    SecCompanyFactsAdapter,
    Sp500UniverseAdapter,
    UsmpdAdapter,
    YahooPriceAdapter,
)
from worldline_api.sources.base import AdapterResult, ProgressCallback, noop_progress
from worldline_api.storage import read_json, sha256_file, utc_now_iso, write_json_atomic

MARKET_CONTEXT_TICKERS = [
    "SPY",
    "QQQ",
    "IWM",
    "DIA",
    "^VIX",
    "^VIX3M",
    "DX-Y.NYB",
    "CL=F",
    "GLD",
    "TLT",
    "HYG",
    "LQD",
    "XLK",
    "XLF",
    "XLV",
    "XLY",
    "XLP",
    "XLE",
    "XLI",
    "XLB",
    "XLU",
    "XLRE",
    "XLC",
    "IYR",
    "IYZ",
]
PIPELINE_VERSION = "0.2.0"


class WorldlinePipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def run(
        self,
        *,
        requested_as_of: date | None = None,
        force: bool = False,
        include_fundamentals: bool = False,
        run_id: str | None = None,
        progress: ProgressCallback = noop_progress,
    ) -> dict[str, Any]:
        self.settings.ensure_directories()
        run_id = run_id or uuid4().hex
        resolved_as_of = latest_completed_session(requested=requested_as_of)
        latest_snapshot_path = self.settings.snapshot_dir / "latest.json"
        latest_snapshot = read_json(latest_snapshot_path, {})
        latest_manifest = read_json(self.settings.manifest_dir / "latest.json", {})
        latest_macro_missing = any(
            metric.get("label") == "10Y" and metric.get("value") == "N/A"
            for metric in latest_snapshot.get("ribbon", [])
        )
        latest_coverage = latest_snapshot.get("coverage", {})
        latest_sources = latest_snapshot.get("sources", [])
        latest_has_partial_source = any(
            source.get("status") == "partial" for source in latest_sources
        )
        coverage_complete = latest_coverage.get("fresh_entities") == latest_coverage.get(
            "universe_entities"
        )
        universe_entities = int(latest_coverage.get("universe_entities") or 0)
        directional_entities = int(latest_coverage.get("directional_entities") or 0)
        if directional_entities == 0:
            directional_entities = int(latest_coverage.get("advancing") or 0) + int(
                latest_coverage.get("declining") or 0
            )
        latest_has_usable_cross_section = universe_entities > 0 and directional_entities >= int(
            universe_entities * 0.8
        )
        should_reuse = (
            not force
            and latest_manifest.get("pipeline_version") == PIPELINE_VERSION
            and latest_snapshot.get("as_of") == resolved_as_of.isoformat()
            and not latest_macro_missing
            and not include_fundamentals
            and bool(latest_sources)
            and coverage_complete
            and latest_has_usable_cross_section
            and not latest_has_partial_source
        )
        if should_reuse:
            previous_manifest = read_json(self.settings.manifest_dir / "latest.json", None)
            if previous_manifest:
                write_json_atomic(
                    self.settings.manifest_dir
                    / "by_session"
                    / f"{resolved_as_of.isoformat()}.json",
                    previous_manifest,
                )
            progress("snapshot", 1, 1, "Reusing same-session snapshot")
            return {
                "run_id": run_id,
                "status": "cached",
                "requested_as_of": requested_as_of.isoformat() if requested_as_of else None,
                "resolved_as_of": resolved_as_of.isoformat(),
                "snapshot_path": str(latest_snapshot_path),
                "snapshot_summary": {
                    "as_of": latest_snapshot.get("as_of"),
                    "coverage": latest_snapshot.get("coverage"),
                    "prediction": latest_snapshot.get("prediction"),
                },
                "message": "Same complete trading session already has a valid snapshot",
            }

        results: list[AdapterResult] = []
        progress("universe", 0, 1, "Resolving current S&P 500 universe")
        universe_result = Sp500UniverseAdapter(self.settings).ingest(force=force)
        results.append(universe_result)
        universe = pd.read_parquet(universe_result.path)
        tickers = universe["ticker"].astype(str).tolist()
        progress("universe", 1, 1, f"Resolved {len(tickers)} entities")

        yahoo = YahooPriceAdapter(self.settings)
        results.append(
            yahoo.ingest(
                tickers=tickers,
                as_of=resolved_as_of,
                dataset_name="sp500_stocks",
                force=force,
                progress=progress,
            )
        )
        results.append(
            yahoo.ingest(
                tickers=MARKET_CONTEXT_TICKERS,
                as_of=resolved_as_of,
                dataset_name="market_context",
                force=force,
                progress=progress,
            )
        )
        results.append(
            UsmpdAdapter(self.settings).ingest(as_of=resolved_as_of, force=force, progress=progress)
        )
        results.append(
            MacroContextAdapter(self.settings).ingest(
                as_of=resolved_as_of,
                force=force,
                progress=progress,
            )
        )
        if include_fundamentals:
            results.append(
                SecCompanyFactsAdapter(self.settings).ingest(
                    universe=universe,
                    as_of=resolved_as_of,
                    force=force,
                    progress=progress,
                )
            )
        else:
            results.append(
                AdapterResult(
                    source="sec_companyfacts",
                    status="not_requested",
                    message="Enable SEC fundamentals explicitly for the long per-company run",
                )
            )

        progress("snapshot", 0, 1, "Rebuilding latest metrics from preserved history")
        snapshot = build_market_snapshot(self.settings, as_of=resolved_as_of)
        source_payloads = [result.to_dict() for result in results]
        snapshot["sources"] = source_payloads
        write_json_atomic(Path(snapshot["snapshot_path"]), snapshot)
        write_json_atomic(Path(snapshot["latest_path"]), snapshot)
        progress("snapshot", 1, 1, "Snapshot complete")

        file_hashes = {
            str(result.path.relative_to(self.settings.project_root)): sha256_file(result.path)
            for result in results
            if result.path is not None and result.path.exists()
        }
        manifest = {
            "schema_version": 1,
            "pipeline_version": PIPELINE_VERSION,
            "run_id": run_id,
            "created_at": utc_now_iso(),
            "requested_as_of": requested_as_of.isoformat() if requested_as_of else None,
            "resolved_as_of": resolved_as_of.isoformat(),
            "configured_start": self.settings.data_start.isoformat(),
            "universe_mode": "current_sp500_snapshot_prototype",
            "incremental_policy": (
                "seven-day overlap for prices; fourteen-day overlap per macro series; "
                "retrieval snapshots preserve future macro revisions"
            ),
            "force": force,
            "include_fundamentals": include_fundamentals,
            "sources": source_payloads,
            "file_hashes": file_hashes,
            "snapshot_path": snapshot["snapshot_path"],
            "prediction": snapshot["prediction"],
        }
        manifest_path = self.settings.manifest_dir / f"run_{run_id}.json"
        write_json_atomic(manifest_path, manifest)
        write_json_atomic(self.settings.manifest_dir / "latest.json", manifest)
        session_manifest_path = (
            self.settings.manifest_dir / "by_session" / f"{resolved_as_of.isoformat()}.json"
        )
        write_json_atomic(session_manifest_path, manifest)
        return {
            "run_id": run_id,
            "status": "completed",
            "requested_as_of": manifest["requested_as_of"],
            "resolved_as_of": manifest["resolved_as_of"],
            "manifest_path": str(manifest_path),
            "session_manifest_path": str(session_manifest_path),
            "snapshot_path": snapshot["snapshot_path"],
            "sources": source_payloads,
            "snapshot_summary": {
                "as_of": snapshot["as_of"],
                "coverage": snapshot["coverage"],
                "prediction": snapshot["prediction"],
            },
        }
