"""Deployment settings. Secrets are server-side and never returned by diagnostics."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs, urlsplit

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EXTENSION_ORIGIN = "chrome-extension://babbfdkblbpojimiabihmmiioakcfjnc"


class RuntimeSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)
    record_env: Literal["development", "production"] = "development"
    record_data_dir: Path = Path("data")
    record_admin_key: SecretStr = SecretStr("")
    record_allowed_origins: str = EXTENSION_ORIGIN
    record_public_url: str = ""
    record_requests_per_minute: int = Field(default=20, ge=1, le=1000)
    record_max_concurrent_jobs: int = Field(default=2, ge=1, le=8)
    record_max_pending_jobs: int = Field(default=20, ge=1, le=200)
    record_history_days: int = Field(default=7, ge=1, le=90)
    record_body_limit: int = Field(default=220_000, ge=1000, le=1_000_000)
    record_search_provider: Literal["none", "brave", "searxng", "gdelt"] = "none"
    brave_search_api_key: SecretStr = SecretStr("")
    searxng_url: str = "http://search:8080"
    record_search_results: int = Field(default=5, ge=1, le=8)
    record_fetch_budget: float = Field(default=12, ge=1, le=30)
    ollama_model: str = ""
    ollama_base_url: str = "http://127.0.0.1:11434"
    database_url: SecretStr = SecretStr("")
    record_llm_provider: Literal["none", "ollama", "compatible"] = "none"
    record_llm_base_url: str = "https://api.groq.com/openai/v1"
    record_llm_api_key: SecretStr = SecretStr("")
    record_llm_model: str = ""
    record_llm_timeout: float = Field(default=90, ge=5, le=180)
    record_generate_summary: bool = True
    rag_embedding_model: str = ""
    rag_db_path: str = ""

    @property
    def database_path(self) -> str:
        return self.database_url.get_secret_value() or str(self.record_data_dir / "record.sqlite3")

    @property
    def index_path(self) -> str:
        return (
            self.database_url.get_secret_value()
            or self.rag_db_path
            or str(self.record_data_dir / "evidence.sqlite3")
        )

    @property
    def origins(self) -> list[str]:
        values = [
            value.strip().rstrip("/")
            for value in self.record_allowed_origins.split(",")
            if value.strip()
        ]
        if self.record_public_url:
            values.append(self.record_public_url.rstrip("/"))
        return values

    @model_validator(mode="after")
    def deployment_contract(self):
        if self.record_env == "production" and len(self.record_admin_key.get_secret_value()) < 32:
            raise ValueError("production requires RECORD_ADMIN_KEY with at least 32 characters")
        if (
            self.record_search_provider == "brave"
            and not self.brave_search_api_key.get_secret_value()
        ):
            raise ValueError("Brave search requires BRAVE_SEARCH_API_KEY")
        if self.record_env == "production" and not self.database_url.get_secret_value().startswith(
            ("postgres://", "postgresql://")
        ):
            raise ValueError("Heroku production requires a Postgres DATABASE_URL")
        if self.record_env == "production":
            database = self.database_url.get_secret_value()
            if "sslmode" not in parse_qs(urlsplit(database).query):
                self.database_url = SecretStr(
                    database + ("&" if "?" in database else "?") + "sslmode=require"
                )
        if self.record_llm_provider == "compatible":
            parsed = urlsplit(self.record_llm_base_url)
            if (
                parsed.scheme != "https"
                or not parsed.hostname
                or parsed.username
                or parsed.password
            ):
                raise ValueError(
                    "hosted model API requires an HTTPS URL without embedded credentials"
                )
            if not self.record_llm_model or not self.record_llm_api_key.get_secret_value():
                raise ValueError(
                    "hosted generation requires RECORD_LLM_MODEL and RECORD_LLM_API_KEY"
                )
        for value in (self.searxng_url, self.ollama_base_url):
            url = urlsplit(value)
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.username
                or url.password
            ):
                raise ValueError("provider addresses must be HTTP(S) URLs without credentials")
        if "*" in self.origins or "null" in self.origins:
            raise ValueError("allowed origins must be explicit origins")
        return self


@lru_cache(maxsize=1)
def runtime_settings() -> RuntimeSettings:
    return RuntimeSettings()
