"""Application configuration loaded from environment variables / .env file.

All tunable values live here so that the rest of the code base has no
hard-coded paths, model names or thresholds.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

SUPPORTED_PROVIDERS = ("openai", "gemini", "ollama")


def _path_from_env(name: str, default: str) -> Path:
    value = Path(os.getenv(name, default))
    return value if value.is_absolute() else PROJECT_ROOT / value


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Instantiate via :func:`get_settings`."""

    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "openai").strip().lower())
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.8-flash"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen2.5:7b"))
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0")))
    request_timeout: int = field(default_factory=lambda: int(os.getenv("LLM_TIMEOUT_SECONDS", "60")))
    llm_max_retries: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "3")))
    llm_max_retry_wait: float = field(default_factory=lambda: float(os.getenv("LLM_MAX_RETRY_WAIT_SECONDS", "65")))

    data_dir: Path = field(default_factory=lambda: _path_from_env("DATA_DIR", "data"))
    database_path: Path = field(default_factory=lambda: _path_from_env("DATABASE_PATH", "data/tickets.db"))
    log_dir: Path = field(default_factory=lambda: _path_from_env("LOG_DIR", "logs"))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())

    kb_top_k: int = field(default_factory=lambda: int(os.getenv("KB_TOP_K", "2")))
    kb_min_score: float = field(default_factory=lambda: float(os.getenv("KB_MIN_SCORE", "2.0")))
    min_description_length: int = field(default_factory=lambda: int(os.getenv("MIN_DESCRIPTION_LENGTH", "10")))

    @property
    def employees_file(self) -> Path:
        return self.data_dir / "employees.json"

    @property
    def seed_tickets_file(self) -> Path:
        return self.data_dir / "seed_tickets.json"

    @property
    def system_status_file(self) -> Path:
        return self.data_dir / "system_status.json"

    @property
    def knowledge_base_dir(self) -> Path:
        return self.data_dir / "knowledge_base"

    @property
    def active_model(self) -> str:
        return {
            "openai": self.openai_model,
            "gemini": self.gemini_model,
            "ollama": self.ollama_model,
        }.get(self.llm_provider, "unknown")


def get_settings() -> Settings:
    """Return a fresh Settings object (reads the environment each time)."""
    return Settings()
