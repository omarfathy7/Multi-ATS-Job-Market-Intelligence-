"""CLI script to clean raw dataset, validate invariants, build SQLite warehouse & audit report."""

from __future__ import annotations

import argparse
import json

from job_intel.data.warehouse import run_warehouse_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cleaned Parquet + SQLite FTS5 warehouse.")
    parser.parse_args()
    result = run_warehouse_pipeline()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
