from __future__ import annotations

import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Any
from uuid import uuid4

from worldline_api.pipeline import WorldlinePipeline
from worldline_api.settings import Settings
from worldline_api.storage import read_json, utc_now_iso, write_json_atomic

STAGE_WEIGHTS = {
    "universe": (0, 4),
    "yahoo_sp500_stocks": (4, 48),
    "yahoo_market_context": (52, 12),
    "usmpd": (64, 8),
    "macro_context": (72, 8),
    "sec_companyfacts": (80, 16),
    "snapshot": (96, 4),
}


class PipelineJobManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.pipeline = WorldlinePipeline(settings)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="worldline-pipeline")
        self.lock = threading.Lock()
        self.active_job_id: str | None = None

    def _path(self, job_id: str):
        return self.settings.job_dir / f"{job_id}.json"

    def get(self, job_id: str) -> dict[str, Any] | None:
        return read_json(self._path(job_id), None)

    def active(self) -> dict[str, Any] | None:
        with self.lock:
            job_id = self.active_job_id
        return self.get(job_id) if job_id else None

    def start(
        self,
        *,
        as_of: date | None,
        force: bool,
        include_fundamentals: bool,
    ) -> tuple[dict[str, Any], bool]:
        with self.lock:
            if self.active_job_id:
                active = self.get(self.active_job_id)
                if active and active.get("status") in {"queued", "running"}:
                    return active, False
                self.active_job_id = None

            job_id = uuid4().hex
            now = utc_now_iso()
            job = {
                "id": job_id,
                "status": "queued",
                "created_at": now,
                "updated_at": now,
                "progress": 0,
                "current_stage": "queued",
                "message": "Waiting for the local ingestion worker",
                "request": {
                    "as_of": as_of.isoformat() if as_of else None,
                    "force": force,
                    "include_fundamentals": include_fundamentals,
                },
                "result": None,
                "error": None,
            }
            write_json_atomic(self._path(job_id), job)
            self.active_job_id = job_id
            self.executor.submit(self._execute, job_id, as_of, force, include_fundamentals)
            return job, True

    def _update(self, job_id: str, **changes: Any) -> dict[str, Any]:
        with self.lock:
            job = self.get(job_id)
            if job is None:
                raise KeyError(job_id)
            job.update(changes)
            job["updated_at"] = utc_now_iso()
            write_json_atomic(self._path(job_id), job)
            return job

    def _progress(self, job_id: str, stage: str, completed: int, total: int, message: str) -> None:
        base, weight = STAGE_WEIGHTS.get(stage, (0, 0))
        fraction = 1.0 if total <= 0 else min(max(completed / total, 0), 1)
        overall = min(99, round(base + weight * fraction))
        self._update(
            job_id,
            status="running",
            progress=overall,
            current_stage=stage,
            message=message,
        )

    def _execute(
        self,
        job_id: str,
        as_of: date | None,
        force: bool,
        include_fundamentals: bool,
    ) -> None:
        try:
            self._update(
                job_id,
                status="running",
                current_stage="session",
                message="Resolving the latest fully completed NYSE session",
            )
            result = self.pipeline.run(
                requested_as_of=as_of,
                force=force,
                include_fundamentals=include_fundamentals,
                run_id=job_id,
                progress=lambda stage, completed, total, message: self._progress(
                    job_id, stage, completed, total, message
                ),
            )
            self._update(
                job_id,
                status="completed",
                progress=100,
                current_stage="complete",
                message="Local snapshot is ready",
                result=result,
            )
        except Exception as error:
            self._update(
                job_id,
                status="failed",
                current_stage="failed",
                message=str(error),
                error="".join(traceback.format_exception_only(type(error), error)).strip(),
            )
        finally:
            with self.lock:
                if self.active_job_id == job_id:
                    self.active_job_id = None
