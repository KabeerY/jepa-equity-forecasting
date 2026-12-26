from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    artifact_dir: Path = PROJECT_ROOT / "artifacts"
    data_start: date = Field(default=date(2009, 1, 1), alias="WORLDLINE_DATA_START")

    api_host: str = Field(default="127.0.0.1", alias="WORLDLINE_API_HOST")
    api_port: int = Field(default=8000, alias="WORLDLINE_API_PORT")
    cors_origins: tuple[str, ...] = (
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    )

    sec_user_agent: str | None = Field(default=None, alias="SEC_USER_AGENT")

    yahoo_batch_size: int = Field(default=50, ge=10, le=150, alias="WORLDLINE_YAHOO_BATCH_SIZE")
    yahoo_batch_pause_seconds: float = 1.0
    macro_pause_seconds: float = 0.25
    sec_requests_per_second: float = 4.0
    request_timeout_seconds: float = 60.0
    request_attempts: int = 4

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def snapshot_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def manifest_dir(self) -> Path:
        return self.data_dir / "manifests"

    @property
    def job_dir(self) -> Path:
        return self.manifest_dir / "jobs"

    @property
    def checkpoint_dir(self) -> Path:
        return self.artifact_dir / "checkpoints"

    @property
    def feature_store_dir(self) -> Path:
        return self.processed_dir / "feature_store"

    @property
    def input_contract_path(self) -> Path:
        return self.project_root / "config" / "input_contract.json"

    def ensure_directories(self) -> None:
        for path in (
            self.raw_dir,
            self.processed_dir,
            self.snapshot_dir,
            self.cache_dir,
            self.manifest_dir,
            self.job_dir,
            self.artifact_dir,
            self.checkpoint_dir,
            self.feature_store_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
