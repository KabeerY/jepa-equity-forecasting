from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import date
from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware

from worldline_api.forecast_replay import replay_router
from worldline_api.forecasts import forecast_router
from worldline_api.display_weights import load_display_weights
from worldline_api.exports import export_router
from worldline_api.project_presentation import presentation_router
from worldline_api.jobs import PipelineJobManager
from worldline_api.replay import build_event_response
from worldline_api.schemas import JobView, PipelineRunRequest
from worldline_api.sessions import latest_completed_session
from worldline_api.settings import Settings, get_settings
from worldline_api.snapshot import build_market_snapshot
from worldline_api.storage import read_json


def _sec_configured(settings: Settings) -> bool:
    value = settings.sec_user_agent or ""
    return "@" in value and "contact@example.com" not in value.lower()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    manager = PipelineJobManager(settings)

    @lru_cache(maxsize=48)
    def cached_replay_snapshot(as_of_iso: str, _: str) -> dict[str, Any]:
        return build_market_snapshot(
            settings,
            as_of=date.fromisoformat(as_of_iso),
            persist=False,
            include_input_hashes=False,
        )

    @lru_cache(maxsize=48)
    def cached_event_response(event_date_iso: str, _: str) -> dict[str, Any]:
        return build_event_response(
            settings,
            event_date=date.fromisoformat(event_date_iso),
        )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        manager.executor.shutdown(wait=False, cancel_futures=False)

    app = FastAPI(
        title="JEPA Equity Forecasting API",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    app.include_router(replay_router(settings.artifact_dir / "research/response_v2/e0_2026-11-11"))
    app.include_router(forecast_router())
    app.include_router(export_router(settings))
    app.include_router(presentation_router(settings))

    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        latest = read_json(settings.snapshot_dir / "latest.json", None)
        active = manager.active()
        return {
            "status": "ok",
            "service": "jepa-equity-forecasting-api",
            "version": app.version,
            "credentials": {
                "macro_context": {
                    "configured": True,
                    "required": False,
                    "impact": (
                        "No key: H.15/DBnomics, New York Fed, Treasury and OFR public feeds"
                    ),
                },
                "sec": {
                    "configured": _sec_configured(settings),
                    "required": False,
                    "impact": "Availability-aware fundamentals run only when explicitly enabled",
                },
                "yahoo": {"configured": True, "required": False, "impact": "No API key"},
                "usmpd": {"configured": True, "required": False, "impact": "No API key"},
            },
            "latest_snapshot": None
            if latest is None
            else {
                "as_of": latest.get("as_of"),
                "generated_at": latest.get("generated_at"),
                "entities": latest.get("coverage", {}).get("fresh_entities"),
                "prediction_status": latest.get("prediction", {}).get("status"),
            },
            "active_job": None
            if active is None
            else {
                "id": active.get("id"),
                "status": active.get("status"),
                "progress": active.get("progress"),
            },
        }

    @app.get("/api/v1/pipeline/status")
    def pipeline_status() -> dict[str, Any]:
        return {"active_job": manager.active()}

    @app.post(
        "/api/v1/pipeline/run",
        response_model=JobView,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def run_pipeline(request: PipelineRunRequest, response: Response) -> dict[str, Any]:
        job, created = manager.start(
            as_of=request.as_of,
            force=request.force,
            include_fundamentals=request.include_fundamentals,
        )
        if not created:
            response.status_code = status.HTTP_200_OK
        return job

    @app.get("/api/v1/jobs/{job_id}", response_model=JobView)
    def job(job_id: str) -> dict[str, Any]:
        payload = manager.get(job_id)
        if payload is None:
            raise HTTPException(status_code=404, detail="Pipeline job not found")
        return payload

    @app.get("/api/v1/universe/weights")
    def universe_weights() -> dict[str, Any]:
        return load_display_weights(settings)

    @app.get("/api/v1/snapshots/latest")
    def latest_snapshot() -> dict[str, Any]:
        payload = read_json(settings.snapshot_dir / "latest.json", None)
        if payload is None:
            raise HTTPException(status_code=404, detail="No completed snapshot yet")
        return payload

    @app.get("/api/v1/snapshots/replay")
    def replay_snapshot(as_of: date) -> dict[str, Any]:
        latest = read_json(settings.snapshot_dir / "latest.json", None)
        if latest is None:
            raise HTTPException(status_code=404, detail="No completed snapshot yet")
        history = latest.get("history", {})
        history_start = date.fromisoformat(str(history.get("history_start")))
        history_end = date.fromisoformat(str(history.get("history_end")))
        if as_of < history_start or as_of > history_end:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Replay date must be between {history_start.isoformat()} "
                    f"and {history_end.isoformat()}"
                ),
            )
        resolved = latest_completed_session(requested=as_of)
        dataset_hash = str(
            latest.get("input_hashes", {}).get(
                "data/processed/prices/sp500_stocks.parquet",
                latest.get("generated_at", "unversioned"),
            )
        )
        payload = cached_replay_snapshot(resolved.isoformat(), dataset_hash).copy()
        payload["requested_as_of"] = as_of.isoformat()
        payload["data_mode"] = "historical_replay_current_constituent_panel"
        payload["truth_note"] = (
            "Historical replay over stored prices for today's constituent set. "
            "Useful for interface inspection, not a survivorship-safe research sample."
        )
        return payload

    @app.get("/api/v1/events/{event_date}/response")
    def event_response(event_date: date) -> dict[str, Any]:
        latest = read_json(settings.snapshot_dir / "latest.json", None)
        if latest is None:
            raise HTTPException(status_code=404, detail="No completed snapshot yet")
        dataset_hash = str(
            latest.get("input_hashes", {}).get(
                "data/processed/prices/sp500_stocks.parquet",
                latest.get("generated_at", "unversioned"),
            )
        )
        try:
            return cached_event_response(event_date.isoformat(), dataset_hash)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.get("/api/v1/universe")
    def universe() -> dict[str, Any]:
        path = settings.processed_dir / "universe_current.parquet"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Universe has not been ingested yet")
        frame = pd.read_parquet(path)
        columns = [
            column
            for column in ("ticker", "company", "sector", "sub_industry", "cik")
            if column in frame
        ]
        return {"count": len(frame), "entities": frame[columns].to_dict("records")}

    @app.get("/api/v1/input-contract")
    def input_contract() -> dict[str, Any]:
        payload = read_json(settings.input_contract_path, None)
        if payload is None:
            raise HTTPException(status_code=404, detail="Input semantics contract is missing")
        return payload

    @app.get("/api/v1/stocks/{ticker}/history")
    def stock_history(
        ticker: str,
        start: date | None = None,
        end: date | None = None,
        limit: int = Query(default=5000, ge=20, le=10000),
    ) -> dict[str, Any]:
        path = settings.processed_dir / "prices" / "sp500_stocks.parquet"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Price panel has not been ingested yet")
        symbol = ticker.strip().upper().replace(".", "-")
        frame = pd.read_parquet(path)
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame[frame["ticker"] == symbol].sort_values("date")
        if start:
            frame = frame[frame["date"].dt.date >= start]
        if end:
            frame = frame[frame["date"].dt.date <= end]
        if frame.empty:
            raise HTTPException(status_code=404, detail=f"No stored history for {symbol}")
        frame = frame.tail(limit).copy()
        keep = [
            column
            for column in (
                "date",
                "open",
                "high",
                "low",
                "close",
                "adj_close",
                "volume",
                "dividends",
                "stock_splits",
            )
            if column in frame
        ]
        records = json.loads(frame[keep].to_json(orient="records", date_format="iso"))
        for record in records:
            record["date"] = str(record["date"])[:10]
        return {
            "ticker": symbol,
            "count": len(records),
            "first_date": records[0]["date"],
            "last_date": records[-1]["date"],
            "history": records,
        }

    return app


app = create_app()
