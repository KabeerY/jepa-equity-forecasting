from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field


class PipelineRunRequest(BaseModel):
    as_of: date | None = None
    force: bool = False
    include_fundamentals: bool = False


class JobView(BaseModel):
    id: str
    status: Literal["queued", "running", "completed", "failed"]
    created_at: str
    updated_at: str
    progress: int = Field(ge=0, le=100)
    current_stage: str
    message: str
    request: dict[str, Any]
    result: dict[str, Any] | None = None
    error: str | None = None
