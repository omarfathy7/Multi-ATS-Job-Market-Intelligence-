---
name: job-intel-ops
description: >-
  Project-specific operational verification runbook for the Multi-ATS Job Market
  Intelligence Platform. Use when verifying pinned dataset ingestion, rebuilding
  the Parquet + SQLite FTS5 warehouse, checking grouped-CV ML artifacts, or
  running FastAPI + UI integration smoke checks in this repository.
---

# Job Intel Ops (Project Verification Runbook)

Execute all commands from the repository root using the project virtual environment Python (`.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on POSIX).

## 1. Environment & Quality Gate
```bash
ruff check src scripts tests
ruff format --check src scripts tests
pytest
```

## 2. Data Pipeline Verification
1. Confirm `data/raw/source_metadata.json` records pinned revision `fc9787e07b2a9b5f11a470c503c36e854abd6378` and exact SHA-256 checksum of `nextgig_jobs_2026-06.parquet` (112,816 rows x 47 cols).
2. Run `python scripts/build_warehouse.py` and verify:
   - `data/processed/jobs_clean.parquet` exists and excludes quarantined columns from ML feature exports.
   - `data/processed/jobs.db` contains indexed `jobs` table + `jobs_fts` FTS5 virtual table with 112,816 rows.
   - `docs/data_audit_report.md` and `data/processed/analytics_summary.json` regenerate cleanly.

## 3. ML & Retrieval Artifact Verification
Run `python scripts/train_models.py` and verify `models/registry.json` records:
- `salary_model`: Company-grouped CV & held-out metrics (`RMSLE`, `MAE`, `MdAE`, `R2`, `within_20pct`) + `pay_basis` ablation.
- `seniority_model`: `StratifiedGroupKFold` metrics (`macro_f1`, `balanced_accuracy`) + title-masking ablation.
- `retrieval_index`: `MRR@10`, `Recall@10`, `nDCG@10` comparing BM25 vs TF-IDF vs Hybrid LSA.
- `skill_clusters`: Cluster count `k` selected by Silhouette score.

## 4. App Smoke Check (Without Docker Execution)
Start `python scripts/run_app.py` and verify HTTP 200 on `/api/v1/health`, `/api/v1/models`, `/api/v1/analytics/overview`, and all 5 HTML pages (`/`, `/salaries`, `/skills`, `/search`, `/predict`). Never invoke `docker build` or `docker compose up` from agent automation.

