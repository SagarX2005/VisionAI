"""Settings read from environment variables. No secrets are hardcoded."""

from __future__ import annotations

import os
from pathlib import Path


def data_dir() -> Path:
    path = Path(os.environ.get("VISIONFLOW_DATA_DIR", "./data")).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def database_url() -> str:
    return os.environ.get("DATABASE_URL", f"sqlite:///{data_dir() / 'visionflow.db'}")


def max_upload_bytes() -> int:
    return int(float(os.environ.get("VISIONFLOW_MAX_UPLOAD_MB", "500")) * 1024 * 1024)


def max_files() -> int:
    return int(os.environ.get("VISIONFLOW_MAX_FILES", "20000"))


def llm_model() -> str:
    return os.environ.get("VISIONFLOW_LLM_MODEL", "claude-sonnet-5-5")
