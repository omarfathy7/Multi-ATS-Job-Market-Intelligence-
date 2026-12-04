"""Pinned Hugging Face dataset acquisition and integrity verification."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq

from job_intel.config import AppSettings, get_logger, get_settings

logger = get_logger(__name__)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def build_hf_download_url(repo_id: str, revision: str, filename: str) -> str:
    """Return deterministic Hugging Face resolve URL for a pinned revision."""
    return f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{filename}"


def _fetch_hf_metadata(repo_id: str) -> dict[str, Any]:
    """Fetch public dataset API metadata from Hugging Face (best-effort)."""
    api_url = f"https://huggingface.co/api/datasets/{repo_id}"
    try:
        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            resp = client.get(api_url)
            resp.raise_for_status()
            payload = resp.json()
            return {
                "api_id": payload.get("id"),
                "latest_sha_seen": payload.get("sha"),
                "last_modified": payload.get("lastModified"),
                "downloads": payload.get("downloads"),
            }
    except Exception as exc:  # pragma: no cover - network metadata is best-effort
        logger.warning("Could not fetch Hugging Face API metadata: %s", exc)
        return {}


def acquire_dataset(settings: AppSettings | None = None, force: bool = False) -> dict[str, Any]:
    """Download the pinned raw Parquet file if absent or forced, and verify integrity."""
    cfg = settings or get_settings()
    ds_cfg = cfg.config["dataset"]
    repo_id = ds_cfg["repo_id"]
    revision = ds_cfg["revision"]
    filename = ds_cfg["filename"]

    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    target_path = cfg.raw_parquet_path
    meta_path = cfg.source_metadata_path

    if target_path.exists() and meta_path.exists() and not force:
        existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_sha = sha256_file(target_path)
        if existing_meta.get("revision") == revision and existing_meta.get("sha256") == actual_sha:
            logger.info(
                "Raw dataset already verified at %s (%s rows, sha256=%s...)",
                target_path,
                existing_meta.get("num_rows"),
                actual_sha[:12],
            )
            return existing_meta

    url = build_hf_download_url(repo_id=repo_id, revision=revision, filename=filename)
    part_path = target_path.with_suffix(".parquet.part")
    logger.info("Downloading pinned dataset revision %s from %s", revision[:12], url)

    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with part_path.open("wb") as out:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    out.write(chunk)

    part_path.replace(target_path)

    pf = pq.ParquetFile(target_path)
    meta = pf.metadata
    schema = pf.schema_arrow
    file_sha256 = sha256_file(target_path)

    metadata: dict[str, Any] = {
        "repo_id": repo_id,
        "revision": revision,
        "filename": filename,
        "download_url": url,
        "license": ds_cfg["license"],
        "attribution": ds_cfg["attribution"],
        "snapshot_label": ds_cfg["snapshot_label"],
        "acquired_at_utc": datetime.now(UTC).isoformat(),
        "file_bytes": target_path.stat().st_size,
        "sha256": file_sha256,
        "num_rows": int(meta.num_rows),
        "num_columns": int(meta.num_columns),
        "num_row_groups": int(meta.num_row_groups),
        "columns": [{"name": field.name, "type": str(field.type)} for field in schema],
        "hf_api_snapshot": _fetch_hf_metadata(repo_id),
    }

    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info(
        "Dataset acquired & verified: %s rows x %s cols (%s bytes, sha256=%s...)",
        metadata["num_rows"],
        metadata["num_columns"],
        metadata["file_bytes"],
        file_sha256[:12],
    )
    return metadata
