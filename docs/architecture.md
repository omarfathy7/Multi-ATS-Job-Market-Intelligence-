# System Architecture — Multi-ATS Job Market Intelligence Platform

## 1. Design Philosophy
This platform follows an **academic, production-minded monolith** architecture:
- **Simplicity & Maintainability:** Single Python 3.12+ package (`src/job_intel`), zero external database daemons, zero separate JavaScript bundler (`node_modules`).
- **Reproducibility & Traceability:** Pinned Hugging Face dataset SHA (`fc9787e07b2a9b5f11a470c503c36e854abd6378`), immutable raw Parquet, centralized JSON config (`configs/settings.json`), and persisted experiment metadata (`models/registry.json`).
- **No Notebook-Only Logic:** Core cleaning, warehouse builders, ML pipelines, and retrieval engines live in tested modules under `src/job_intel/` and are imported by both CLI scripts, Jupyter notebooks, and FastAPI endpoints.

## 2. End-to-End Data & ML Architecture

```mermaid
flowchart TB
    subgraph Offline["Offline Data & ML Pipelines"]
        A["Hugging Face Snapshot<br/>(112,816 rows x 47 cols)"] -->|"scripts/acquire_data.py"| B["data/raw/nextgig_jobs_2026-06.parquet<br/>+ source_metadata.json"]
        B -->|"src/job_intel/data/cleaning.py"| C["data/processed/jobs_clean.parquet<br/>+ docs/data_audit_report.md"]
        C -->|"src/job_intel/data/warehouse.py"| D["data/processed/jobs.db<br/>(SQLite + FTS5 + skill_stats)"]
        C -->|"src/job_intel/data/warehouse.py"| E["data/processed/analytics_summary.json"]
        C -->|"scripts/train_models.py"| F["models/salary_pipeline.joblib<br/>models/level_pipeline.joblib<br/>models/retrieval_*.npz + registry.json"]
        C -->|"shared imports"| G["notebooks/ 01–04<br/>(Executed Academic Reports)"]
    end

    subgraph Online["Online FastAPI + Jinja2 Serving"]
        D --> H["FastAPI App (src/job_intel/api/app.py)"]
        E --> H
        F --> H
        H -->|"/api/v1/* JSON"| I["Pydantic v2 Contracts"]
        H -->|"Jinja2 SSR + Vanilla JS"| J["5-Page Analytical UI<br/>(Overview, Salaries, Skills, Search, Predict)"]
    end
```

## 3. Storage Decisions
| Artifact | Format | Why Chosen |
|---|---|---|
| Raw snapshot | Parquet (`39.8 MB`) | Immutable, compact columnar storage matching upstream HF release. |
| Cleaned analytical table | Parquet (`jobs_clean.parquet`) | Fast column-projected reads in Pandas/PyArrow for ML training and notebooks. |
| Online search & filtering | SQLite + FTS5 (`jobs.db`) | Stdlib Python (zero server setup); B-tree indexes + FTS5 BM25 deliver sub-20ms paginated queries with minimal RAM overhead. |
| Precomputed dashboards | JSON (`analytics_summary.json`) | Sub-5ms initial load for unfiltered overview, salary, skill, and cluster views. |
| Semantic search vectors | Compressed NumPy (`float32` LSA + CSR TF-IDF) | Compact (~30 MB LSA vectors in RAM) allowing exact cosine similarity across all 112,816 postings in tens of milliseconds on CPU. |

## 4. Machine Learning & Leakage Safeguards
1. **Company-Grouped Splitting:** Because the top 100 companies generate `29.3%` of postings and `(company_name, title)` pairs repeat `29,768` times, both Salary (`GroupShuffleSplit` / `GroupKFold`) and Seniority (`StratifiedGroupKFold`) group strictly by `company_name`.
2. **Text Compensation Scrubbing:** Explicit `$digit` and hourly/annual rate expressions are redacted (`[COMP_REDACTED]`) before feature extraction in salary pipelines.
3. **Quarantined Columns:** Corrupted/column-shifted fields (`salary_type`, `pay_frequency`, `bonus`, `equity`, `on_target_earnings`, `work_authorization_requirements`, `security_clearance`) are dropped before modeling and dashboard KPIs.
4. **Required Ablations:** Salary regression quantifies `pay_basis` impact; Seniority classification quantifies title-keyword masking (`senior`, `intern`, `director`, etc.).

