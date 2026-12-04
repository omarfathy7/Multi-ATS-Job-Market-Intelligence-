"""Local application entrypoint starting FastAPI via Uvicorn."""

from __future__ import annotations

import uvicorn

from job_intel.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "job_intel.api.app:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
