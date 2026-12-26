"""Save dashboard JSON inside the project instead of the browser Downloads folder."""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from worldline_api.settings import Settings
from worldline_api.storage import write_bytes_atomic


class ExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["forecasts", "inputs", "simulations", "market"]
    payload: dict


def save_project_export(settings: Settings, request: ExportRequest) -> dict:
    payload = request.payload
    required = {
        "forecasts": ("receipt_id", "model_id", "forecasts"),
        "inputs": ("receipt_id", "ticker", "model_input_tensors"),
        "simulations": ("receipt_id", "ticker", "simulated_end_values"),
        "market": ("as_of", "stocks"),
    }[request.kind]
    if any(key not in payload for key in required):
        raise ValueError("This export is missing required dashboard fields")
    try:
        content = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()
    except (TypeError, ValueError) as error:
        raise ValueError("Exports must contain finite JSON values") from error
    if len(content) > 5_000_000:
        raise ValueError("Export exceeds the 5 MB limit")
    now = datetime.now(UTC)
    label = str(payload.get("ticker") or payload.get("as_of") or "snapshot")
    label = re.sub(r"[^A-Za-z0-9_-]", "_", label)[:40] or "snapshot"
    filename = f"{request.kind}_{label}_{now.strftime('%H%M%S')}_{uuid.uuid4().hex[:8]}.json"
    directory = settings.project_root / "exports" / request.kind / now.date().isoformat()
    path = directory / filename
    # Reject symlink redirection outside this project's export area.
    export_root = settings.project_root.resolve() / "exports"
    if not directory.resolve().is_relative_to(export_root):
        raise ValueError("Export destination is outside the project export folder")
    directory.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(path, content)
    return {
        "relative_path": path.relative_to(settings.project_root).as_posix(),
        "saved_at": now.isoformat(),
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def export_router(settings: Settings) -> APIRouter:
    router = APIRouter(prefix="/api/v1/exports", tags=["Project exports"])

    @router.post("", status_code=201)
    def save_export(request: ExportRequest):
        try:
            return save_project_export(settings, request)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    return router
