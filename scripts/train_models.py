"""CLI script to train & evaluate salary, seniority, clustering, and hybrid retrieval models."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from job_intel.config import get_logger, get_settings
from job_intel.ml.salary import train_and_evaluate_salary_model
from job_intel.ml.seniority import train_and_evaluate_seniority_model
from job_intel.ml.skills_and_search import train_retrieval_and_skills

logger = get_logger(__name__)


def render_ml_evaluation_markdown(registry: dict[str, Any]) -> str:
    """Render actual experimental metrics into docs/ml_evaluation_report.md."""
    sal = registry["salary_model"]
    sen = registry["seniority_model"]
    ret = registry["retrieval_and_skills"]

    lines = [
        "# Machine Learning & Retrieval Evaluation Report",
        "",
        f"Generated from actual training & evaluation runs (`{registry['trained_at_utc']}`).",
        f"Dataset revision SHA: `{registry['dataset_revision']}`",
        "",
        "## 1. Annualized USD Salary Regression",
        f"- **Scope:** `{sal['train_rows'] + sal['test_rows']:,}` clean annualizable USD postings (`{sal['train_rows']:,}` train / `{sal['test_rows']:,}` held-out test, grouped by `company_name`).",
        f"- **Selected Model:** `{sal['selected_model']}` (wrapped in `TransformedTargetRegressor(log1p / expm1)`).",
        "",
        "| Model (5-Fold GroupKFold CV, No `pay_basis`) | RMSLE | R² (log) | MAE ($) | MdAE ($) | Within 20% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m_name, m in sal["cv_comparison_no_pay_basis"].items():
        lines.append(
            f"| `{m_name}` | {m['rmsle']} | {m['r2_log']} | ${m['mae_usd']:,.0f} | ${m['mdae_usd']:,.0f} | {m['within_20pct']}% |"
        )
    ht = sal["held_out_test_metrics"]
    ab = sal["ablation_with_pay_basis_test"]
    lines += [
        "",
        f"- **Held-Out Test (`{sal['selected_model']}`, no `pay_basis`):** RMSLE=`{ht['rmsle']}`, R²(log)=`{ht['r2_log']}`, MAE=`${ht['mae_usd']:,.0f}`, MdAE=`${ht['mdae_usd']:,.0f}`, Within-20%=`{ht['within_20pct']}%`",
        f"- **Ablation (with `pay_basis` included):** RMSLE=`{ab['rmsle']}`, R²(log)=`{ab['r2_log']}`, MAE=`${ab['mae_usd']:,.0f}`, MdAE=`${ab['mdae_usd']:,.0f}`, Within-20%=`{ab['within_20pct']}%`",
        f"- **Stratified Test by Pay Basis:** `{sal['stratified_test_by_pay_basis']}`",
        "",
        "## 2. Seniority / Job-Level Classification",
        f"- **Scope:** `{sen['train_rows'] + sen['test_rows']:,}` labeled postings (`{sen['train_rows']:,}` train / `{sen['test_rows']:,}` held-out test, `StratifiedGroupKFold` by `company_name`).",
        f"- **Selected Model:** `{sen['selected_model']}`",
        "",
        "| Model (4-Fold StratifiedGroupKFold CV) | Macro-F1 | Balanced Accuracy | Weighted-F1 |",
        "|---|---:|---:|---:|",
    ]
    for m_name, m in sen["cv_comparison"].items():
        lines.append(
            f"| `{m_name}` | {m['macro_f1']} | {m['balanced_accuracy']} | {m['weighted_f1']} |"
        )
    st = sen["held_out_test_metrics"]
    sa = sen["ablation_title_keywords_masked_test"]
    lines += [
        "",
        f"- **Held-Out Test (Full Features):** Macro-F1=`{st['macro_f1']}`, Balanced Acc=`{st['balanced_accuracy']}`, Weighted-F1=`{st['weighted_f1']}`",
        f"- **Title-Masking Ablation Test:** Macro-F1=`{sa['macro_f1']}`, Balanced Acc=`{sa['balanced_accuracy']}`, Weighted-F1=`{sa['weighted_f1']}`",
        "",
        "## 3. Hybrid Job Retrieval & Skills Clustering",
        f"- **Clustering (`{ret['clustering'].get('selected_algorithm', 'KMeans')}` on SVD-30 skill profiles):** selected `k = {ret['clustering']['selected_k']}`; silhouette scores = `{ret['clustering']['silhouette_scores']}`",
        f"- **Retrieval Benchmark (`title` masked, query = `skills + description`, {ret['retrieval']['corpus_size']:,} corpus, selected `{ret['retrieval'].get('selected_winner', 'tfidf_uniform')}`):**",
        "",
        "| Method | MRR@10 | Recall@10 | nDCG@10 |",
        "|---|---:|---:|---:|",
    ]
    for r_name, r in ret["retrieval"]["benchmark_title_masked"].items():
        lines.append(f"| `{r_name}` | {r['mrr_at_10']} | {r['recall_at_10']} | {r['ndcg_at_10']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate all ML & IR pipelines.")
    parser.parse_args()

    settings = get_settings()
    if not settings.clean_parquet_path.exists():
        raise FileNotFoundError(
            f"Cleaned Parquet missing at {settings.clean_parquet_path}. Run scripts/build_warehouse.py first."
        )

    logger.info("Loading cleaned Parquet from %s", settings.clean_parquet_path)
    clean_df = pd.read_parquet(settings.clean_parquet_path)

    source_meta = (
        json.loads(settings.source_metadata_path.read_text(encoding="utf-8"))
        if settings.source_metadata_path.exists()
        else {}
    )

    salary_report = train_and_evaluate_salary_model(clean_df, settings=settings)
    seniority_report = train_and_evaluate_seniority_model(clean_df, settings=settings)
    retrieval_report = train_retrieval_and_skills(clean_df, settings=settings)

    registry = {
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "dataset_revision": source_meta.get("revision", settings.config["dataset"]["revision"]),
        "dataset_sha256": source_meta.get("sha256", ""),
        "salary_model": salary_report,
        "seniority_model": seniority_report,
        "retrieval_and_skills": retrieval_report,
    }
    settings.registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    eval_md = render_ml_evaluation_markdown(registry)
    (settings.docs_dir / "ml_evaluation_report.md").write_text(eval_md, encoding="utf-8")

    print(
        json.dumps(
            {
                "registry": str(settings.registry_path),
                "salary_test": salary_report["held_out_test_metrics"],
                "seniority_test": seniority_report["held_out_test_metrics"],
                "retrieval_benchmark": retrieval_report["retrieval"]["benchmark_title_masked"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
