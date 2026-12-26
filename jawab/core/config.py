"""Settings from the environment (and `.env` in development)."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", env_ignore_empty=True, extra="ignore")

    env: Literal["development", "test", "production"] = "development"
    app_version: str = "1.0.0"

    # Database. Without a URL, development starts a real PostgreSQL in EMBEDDED_PG_DIR (pgserver).
    database_url: str | None = None
    embedded_pg_dir: str = ".pgdata"
    db_pool_size: int = 10

    # Browser origins of the app (comma separated). The first one is used in links.
    web_origin: str = "http://localhost:3022"
    cookie_secure: bool = False
    session_days: int = 60

    # Argon2id cost (OWASP baseline: m=19 MiB, t=2, p=1).
    argon2_memory_kib: int = 19_456
    argon2_time_cost: int = 2

    # Hearing, speaking and judging run on this machine.
    models_dir: str = str(ROOT / ".cache" / "models")
    model_threads: int = 0  # 0: half of the machine's processors, at most 4
    rooms: int = 4  # interviews at the same time; one more waits outside

    # With credentials Claude asks about details and rewrites answers. Without them the question bank does.
    ai: Literal["auto", "off"] = "auto"
    anthropic_model: str = "claude-opus-5-6"
    ai_timeout_seconds: float = 60.0
    ai_probe_seconds: float = 4.0  # an interviewer who thinks longer than this uses the question from the bank

    # A guest who does not make an account is forgotten, recordings included.
    guest_days: int = 7
    max_upload_mb: int = 5

    rate_limit_enabled: bool = True
    log_level: str = "INFO"
    log_json: bool | None = None

    @model_validator(mode="after")
    def _check_production(self) -> "Settings":
        if self.env == "production" and not self.database_url:
            raise ValueError("DATABASE_URL is required in production")
        return self

    @property
    def allowed_origins(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.web_origin.split(",") if o.strip()]

    @property
    def web_url(self) -> str:
        return self.allowed_origins[0]

    @property
    def json_logs(self) -> bool:
        return self.log_json if self.log_json is not None else self.env == "production"

    @property
    def threads(self) -> int:
        return self.model_threads or max(1, min(4, (os.cpu_count() or 2) // 2))


@lru_cache
def get_settings() -> Settings:
    return Settings()
