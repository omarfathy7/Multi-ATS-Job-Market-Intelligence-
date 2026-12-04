"""Focused follow-up KMeans sweep (k=12..24) keeping the test set untouched until selection."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from job_intel.config import get_settings
from job_intel.ml.benchmark import (
    benchmark_clustering_followup_dev,
    evaluate_selected_clustering_k,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run dev-only KMeans follow-up sweep (k=12..24).")
    parser.add_argument(
        "--finalize-k",
        type=int,
        default=None,
        help="Selected k to evaluate ONCE on the untouched test split.",
    )
    parser.add_argument(
        "--justification",
        type=str,
        default="",
        help="Concise justification recorded alongside test evaluation.",
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Update clustering sections in analytics_summary.json, final_benchmark.json, and registry.json.",
    )
    args = parser.parse_args()

    settings = get_settings()
    clean_df = pd.read_parquet(settings.clean_parquet_path)
    cache_path = settings.models_dir / "clustering_followup_dev.json"

    if args.finalize_k is None:
        dev_rep = benchmark_clustering_followup_dev(clean_df, settings)
        cache_path.write_text(json.dumps(dev_rep, indent=2), encoding="utf-8")
        print(f"Saved dev-only k=12..24 sweep to {cache_path}")
    else:
        if not cache_path.exists():
            raise FileNotFoundError(f"Run without --finalize-k first to generate {cache_path}.")
        dev_rep = json.loads(cache_path.read_text(encoding="utf-8"))
        final_rep = evaluate_selected_clustering_k(
            clean_df,
            settings,
            selected_k=args.finalize_k,
            dev_followup_report=dev_rep,
            justification=args.justification,
            promote=args.promote,
        )
        print(
            json.dumps(
                {
                    "selected_k": final_rep["selected_k"],
                    "held_out_test_metrics": final_rep["held_out_test_metrics"],
                    "promoted": args.promote,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
