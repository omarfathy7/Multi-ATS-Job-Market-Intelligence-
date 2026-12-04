"""CLI script to download and verify the pinned Hugging Face raw dataset."""

from __future__ import annotations

import argparse
import json

from job_intel.data.ingest import acquire_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire pinned Multi-ATS raw Parquet dataset.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download raw parquet even if verified file already exists.",
    )
    args = parser.parse_args()
    metadata = acquire_dataset(force=args.force)
    summary = {k: v for k, v in metadata.items() if k != "columns"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
