"""Configuration, relative path resolution, and logging utilities."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


def _resolve_project_root() -> Path:
    env_root = os.getenv("JOB_INTEL_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[2]


def _resolve_path(raw: str | None, default: Path, root: Path) -> Path:
    if not raw:
        return default
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (root / candidate).resolve()


@dataclass(frozen=True)
class AppSettings:
    """Resolved application paths, runtime settings, and JSON configuration."""

    project_root: Path
    data_dir: Path
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    models_dir: Path
    docs_dir: Path
    config_path: Path
    host: str
    port: int
    log_level: str
    config: dict[str, Any]

    @property
    def raw_parquet_path(self) -> Path:
        filename = self.config["dataset"]["filename"]
        return self.raw_dir / filename

    @property
    def source_metadata_path(self) -> Path:
        return self.raw_dir / "source_metadata.json"

    @property
    def clean_parquet_path(self) -> Path:
        return self.processed_dir / "jobs_clean.parquet"

    @property
    def sqlite_db_path(self) -> Path:
        return self.processed_dir / "jobs.db"

    @property
    def analytics_summary_path(self) -> Path:
        return self.processed_dir / "analytics_summary.json"

    @property
    def registry_path(self) -> Path:
        return self.models_dir / "registry.json"


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Load and cache resolved project configuration."""
    root = _resolve_project_root()
    data_dir = _resolve_path(os.getenv("JOB_INTEL_DATA_DIR"), root / "data", root)
    models_dir = _resolve_path(os.getenv("JOB_INTEL_MODELS_DIR"), root / "models", root)
    config_path = _resolve_path(
        os.getenv("JOB_INTEL_CONFIG_PATH"), root / "configs" / "settings.json", root
    )

    with config_path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    return AppSettings(
        project_root=root,
        data_dir=data_dir,
        raw_dir=data_dir / "raw",
        interim_dir=data_dir / "interim",
        processed_dir=data_dir / "processed",
        models_dir=models_dir,
        docs_dir=root / "docs",
        config_path=config_path,
        host=os.getenv("JOB_INTEL_HOST", "127.0.0.1"),
        port=int(os.getenv("JOB_INTEL_PORT", "8000")),
        log_level=os.getenv("JOB_INTEL_LOG_LEVEL", "INFO").upper(),
        config=cfg,
    )


def get_logger(name: str) -> logging.Logger:
    """Return a consistently formatted logger."""
    level_name = os.getenv("JOB_INTEL_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger
