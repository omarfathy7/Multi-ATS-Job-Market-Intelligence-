# Multi-ATS Job Market Intelligence Platform — Complete Project Guide

Welcome to the **`explanation/`** documentation suite. This guide explains how the entire **Multi-ATS Job Market Intelligence Platform** works from raw data acquisition through machine learning, semantic job retrieval, skills clustering, FastAPI serving, and containerized deployment.

It is written in clear, approachable language so newcomers can understand every step, while preserving exact file paths, algorithms, leakage controls, and verified metrics needed for university presentations, technical interviews, and project defenses.

---

## What This Project Does in One Paragraph

Instead of building a fragile live web scraper, this platform analyzes a pinned June 2026 cross-platform hiring snapshot (**112,816 job postings** across **23 Applicant Tracking Systems** and **13,412 companies** from `NextGig-Rocks/global-job-postings-multi-ats`, CC BY 4.0). It audits and repairs corrupted/dirty fields into a dual **Parquet + SQLite FTS5** analytics warehouse, trains **company-grouped, leakage-controlled ML models** to estimate annualized USD compensation and seniority tiers, builds a **hybrid TF-IDF + LSA similarity engine** with skill-gap recommendations, groups **80,220 tagged postings into 19 skill families**, and serves everything through a **FastAPI REST API** and **5 server-rendered interactive web pages** (without Node.js/npm build complexity).

---

## Navigation Guide

| Guide | Focus Area | Best Read When You Need... |
|---|---|---|
| [01 — Project Overview & Architecture](./01_project_overview_and_architecture.md) | Objectives, non-goals, tech stack rationale, system topology | The "big picture," why each tool was chosen, and how modules connect |
| [02 — Dataset, EDA & Deterministic Cleaning](./02_dataset_eda_and_cleaning.md) | Source provenance, anomalies, quarantined columns, SQLite FTS5 | Dataset facts, corrupted-column audits, normalization rules, and count reconciliation |
| [03 — Feature Engineering & Leakage Control](./03_feature_engineering_and_leakage.md) | Company-grouped splits, leakage guards, sparse `ColumnTransformer` | Why random splits fail here, `$`-scrubbing, title masking, and sparse feature pipelines |
| [04 — ML Models & Benchmarks](./04_ml_models_and_benchmarks.md) | Salary regression, seniority classification, CV tables, ablations | Model selection evidence (`Ridge` vs `LightGBM`), CV `mean ± std`, and inference code |
| [05 — Job Retrieval & Skills Intelligence](./05_retrieval_and_skills_intelligence.md) | 11-config search benchmark, skill-gap engine, PMI, KMeans (`k=19`) | Why `tfidf_uniform` beat hybrid/BM25, how skill gaps work, and the `k=12..24` sweep |
| [06 — API, Frontend & Testing](./06_api_frontend_and_testing.md) | FastAPI `/api/v1/*`, Pydantic v2, Jinja2 + Chart.js, pytest QA | API contracts, UI architecture, chart/dropdown/benchmark fixes, and test gates |
| [07 — Deployment, Reproducibility & Ops](./07_deployment_reproducibility_and_ops.md) | Pipeline CLI order, notebooks, env overrides, Docker & git hygiene | Step-by-step execution runbook, `JOB_INTEL_*` config, and container boundaries |

---

## Suggested Reading Paths

- **Preparing a 10-minute project presentation?** Start with [01 — Architecture](./01_project_overview_and_architecture.md), skim the metric highlights below and in [04 — ML Models](./04_ml_models_and_benchmarks.md), and finish with [05 — Retrieval & Skills](./05_retrieval_and_skills_intelligence.md).
- **Reviewing Data Engineering & SQL?** Read [02 — Dataset & Cleaning](./02_dataset_eda_and_cleaning.md) alongside [`cleaning.py`](../src/job_intel/data/cleaning.py) and [`warehouse.py`](../src/job_intel/data/warehouse.py).
- **Auditing ML methodology & data leakage defenses?** Focus on [03 — Feature Engineering](./03_feature_engineering_and_leakage.md) and [04 — ML Models](./04_ml_models_and_benchmarks.md).
- **Inspecting Web Serving, APIs & Testing?** Read [06 — API, Frontend & Testing](./06_api_frontend_and_testing.md) and [07 — Deployment & Ops](./07_deployment_reproducibility_and_ops.md).

---

## System Architecture at a Glance

```mermaid
flowchart LR
  accTitle: End-to-End Platform Data and Serving Flow
  accDescr: Flow from raw Hugging Face Parquet download through cleaning, SQLite and Parquet warehouse storage, ML and retrieval training, to FastAPI and Jinja2 browser views.
  HF["Raw Snapshot Parquet (112,816 x 47)"] -->|"acquire_data.py (SHA-256 check)"| CLEAN["cleaning.py (NFKC, Scrub, Audit)"]
  CLEAN -->|"validate_cleaned_dataframe"| WH["Parquet + SQLite FTS5 Warehouse"]
  WH -->|"train_models.py / benchmark.py"| ART["Serialized Models and Registry JSON"]
  WH --> API["FastAPI AppState and /api/v1/*"]
  ART --> API
  API --> UI["5 Jinja2 SSR Views + Chart.js"]
```

---

## Verified Snapshot & Model Highlights

| Component | Authoritative Scale / Setup | Selected Winner (Strict CV) | Held-Out Untouched Test Performance |
|---|---|---|---|
| **Dataset Warehouse** | `112,816` rows, `23` ATS platforms, `13,412` companies | `jobs_clean.parquet` + `jobs.db` (SQLite FTS5) | `74,093` US rows; `44,017` clean USD rows (median `$57,000`) |
| **Salary Regression** | `33,058` train / `10,959` test (`GroupKFold` by company) | `ridge` (`0.2688 ± 0.0123` CV RMSLE) | `RMSLE = 0.2753`, `R²(log) = 0.7623`, `MdAE = $8,821.12`, `±20% = 62.16%` |
| **Seniority Classifier** | `45,927` train / `11,483` test (`StratifiedGroupKFold`, 5 tiers) | `lightgbm_balanced` (`0.6928 ± 0.0097` CV Macro-F1) | `Macro-F1 = 0.7197`, `Balanced Acc = 0.7858`, `Weighted-F1 = 0.7137` |
| **Job Similarity Search** | `112,816`-doc index, `400` dev + `400` test title-masked queries | `tfidf_uniform` (`0.6897 ± 0.0981` CV MRR@10, `alpha=1.0`) | `MRR@10 = 0.7336`, `Recall@10 = 0.8900`, `nDCG@10 = 0.7565` (`40.54 ms/q`) |
| **Skills Clustering** | `80,220` postings (`skills_count >= 2`): `64,176` dev / `16,044` test | `kmeans_k19` on L2-normalized `SVD(30)` (`0.3190 ± 0.0055` CV Sil) | `Cosine Silhouette = 0.3349`, `Calinski-Harabasz = 501.7` (`8,000` sample) |

---

## Core Source Reference Map

- Configuration & path resolution: [`configs/settings.json`](../configs/settings.json), [`src/job_intel/config.py`](../src/job_intel/config.py)
- Ingestion, cleaning & warehouse: [`src/job_intel/data/`](../src/job_intel/data/) (`ingest.py`, `cleaning.py`, `warehouse.py`)
- ML, retrieval, clustering & benchmarks: [`src/job_intel/ml/`](../src/job_intel/ml/) (`features.py`, `salary.py`, `seniority.py`, `skills_and_search.py`, `benchmark.py`)
- Web API, schemas & UI: [`src/job_intel/api/`](../src/job_intel/api/) (`schemas.py`, `app.py`) and [`src/job_intel/web/`](../src/job_intel/web/)
- Pipeline & verification scripts: [`scripts/`](../scripts/), [`notebooks/`](../notebooks/), [`tests/`](../tests/)

