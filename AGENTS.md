# Multi-ATS Job Market Intelligence Platform — Project Instructions

This file is the **single source of truth** for engineering, data science, and agent workflows in this repository. Keep instructions concise, evidence-based, and synchronized with actual code.

## 1. Project Identity & Scope
- **Goal:** Academic, production-minded end-to-end ML & analytics platform built on the June 2026 Multi-ATS snapshot (`NextGig-Rocks/global-job-postings-multi-ats`, CC BY 4.0, pinned SHA `fc9787e07b2a9b5f11a470c503c36e854abd6378`).
- **Core Principle:** Simplicity, correctness, and maintainability over unnecessary complexity. Do not introduce redundant libraries, build toolchains, or enterprise infrastructure.
- **Explicit Non-Goals:** Not a live job board (contains zero apply URLs; `date_posted` is ~80.7% missing with noisy dates up to `2027-09-01`). Every UI view must display snapshot scope and CC BY 4.0 attribution to NextGig.

## 2. Approved Architecture & Directory Structure
- `configs/settings.json` — Pinned HF dataset SHA, salary bounds, canonicalization maps, ML split seeds.
- `src/job_intel/` — Shared, testable Python package imported by scripts, notebooks, and API:
  - `config.py` — Relative/env path resolution, JSON settings loader, structured logging.
  - `data/` — `ingest.py`, `cleaning.py`, `warehouse.py` (Parquet + SQLite FTS5 + analytics JSON).
  - `ml/` — `features.py`, `salary.py`, `seniority.py`, `skills_and_search.py`.
  - `api/` — `schemas.py` (Pydantic v2 contracts), `app.py` (FastAPI `/api/v1/*` + Jinja2 SSR routes).
  - `web/` — `templates/` (5 Jinja2 pages) & `static/` (`styles.css`, `app.js`).
- `scripts/` — CLI entrypoints: `acquire_data.py`, `build_warehouse.py`, `train_models.py`, `run_app.py`.
- `notebooks/` — 4 focused academic notebooks (`01`–`04`) importing `src/job_intel` without duplicating core logic.
- `tests/` — Pytest unit, ML pipeline, retrieval, FastAPI integration, and E2E tests.
- `docs/` — Architecture, programmatic audit report, ML evaluation report, and team workflow docs.
- `exampls/` — Read-only reference notebooks and course labs; **never modify**.

## 3. Technology Stack & Conventions
- **Python 3.12+** in local `.venv`; minimal pinned dependencies in `requirements.txt` and `pyproject.toml`:
  - Data: `pandas`, `pyarrow`, stdlib `sqlite3` (FTS5).
  - ML/IR: `scikit-learn`, `lightgbm`, `rank-bm25`, `numpy`.
  - Web/API: `fastapi`, `uvicorn`, `jinja2`, `httpx`.
  - Notebooks/QA: `matplotlib`, `seaborn`, `nbformat`, `nbclient`, `ipykernel`, `pytest`, `ruff`.
- **Frontend:** Server-rendered Jinja2 templates + Vanilla CSS/JS + Chart.js (with accessible HTML table fallbacks). Zero `npm` / `node_modules` build steps.
- **Portability:** Zero machine-specific absolute paths (`D:\...`, `C:\Users\...`). Resolve via `JOB_INTEL_*` env vars or relative repo paths.

## 4. Data Handling & Verified Dataset Limitations
- Treat `data/raw/nextgig_jobs_2026-06.parquet` as **read-only immutable input**.
- **Quarantined Corrupted Columns (Exclude from ML & KPIs):** `salary_type`, `pay_frequency`, `bonus`, `equity`, `on_target_earnings`, `work_authorization_requirements`, `security_clearance` (verified column-shifted/mismatched LLM outputs).
- **Severely Sparse Columns (<10%):** `years_experience_numeric` (0.2%), `occupational_category` (1.9%), `visa_sponsorship_available` (4.0%), `industry` (6.5%), `function` (6.8%), `education_level` (8.9%), plus sparse `date_posted` (19.3%). Never attempt time-series forecasting or full-dataset supervised `industry` classification.
- **Canonicalization Required:** Fold country aliases (`USA`/`US`/`United States of America` -> `United States`), normalize `work_model` variants, safely `json.loads` list fields (`skills_required`, etc.), and normalize skill casing/whitespace.
- **Salary Normalization & Selection Bias:** Restrict salary modeling to clean annualizable USD rows (`yearly` in `[$15k, $1M]`, `hourly` in `[$7.25, $500] * 2080`). Always disclose non-random missingness (MNAR across countries and ATS platforms).

## 5. ML Experimentation & Evaluation Rules
- **No Data Leakage:** Fit all scalers, encoders, TF-IDF, SVD, and target transforms inside `sklearn.pipeline.Pipeline` / `TransformedTargetRegressor`. Scrub `$digit` and rate phrases from text features before salary modeling.
- **Grouped Splits:** Because top 100 companies cover 29.3% of postings and `(company_name, title)` pairs repeat, split and cross-validate by `company_name` (`GroupShuffleSplit`, `GroupKFold`, `StratifiedGroupKFold`).
- **Required Ablations:**
  - Salary regression: evaluate with vs. without `pay_basis` (`hourly`/`yearly`).
  - Seniority classification: evaluate full text vs. title-keyword-masked text.
- **Artifact Traceability:** Persist pipelines via `joblib` / `.npz` alongside `models/registry.json` containing dataset SHA, split counts, and verified metrics. Never fabricate metrics.

## 6. API, Frontend & Testing Standards
- All JSON endpoints live under `/api/v1/*` and strictly match Pydantic v2 models in `src/job_intel/api/schemas.py`.
- UI must never contain hardcoded fake metrics or fabricated job rows; every stat/prediction comes from live API responses or verified warehouse artifacts, with loading, error, and empty states.
- **Checks Required Before Completion:**
  - `ruff check src scripts tests` and `ruff format --check src scripts tests`
  - `pytest` (unit, ML pipeline, retrieval, FastAPI `TestClient` integration, E2E flow)
  - Top-to-bottom notebook execution via `nbclient`

## 7. Skills, Collaboration & User-Owned Boundaries
- **Global Skills:** Read and apply relevant skills discovered via `npx skills ls -g` and `~/.gemini/antigravity/` (`exploratory-data-analysis`, `scikit-learn`, `ml-best-practices`, `ml-pipeline-workflow`, `statistical-analysis`, `scientific-critical-thinking`, `jupyter-notebook`, `notebook-guidance`, `scientific-visualization`, `matplotlib`, `seaborn`, `frontend-design`, `ui-ux-pro-max`, `web-design-guidelines`, `markdown-mermaid-writing`, `scientific-writing`, `managing-python-dependencies`, `devops-engineer`). Do not duplicate them locally.
- **Project Skill:** `.agents/skills/job-intel-ops/SKILL.md` covers repo-specific runbooks only.
- **Git Rules:** Never commit `.venv/`, `.env`, `data/raw/*.parquet`, `data/processed/*.parquet`, `data/processed/*.db`, or `models/*.joblib`/`*.npz`.
- **User-Owned Operations (Agent Must NOT Execute):**
  - Docker builds and container startup (`docker build`, `docker compose up`). Prepare and statically verify `Dockerfile` and `docker-compose.yml` only.
  - GitHub publishing, remote pushes, or external cloud deployment.

