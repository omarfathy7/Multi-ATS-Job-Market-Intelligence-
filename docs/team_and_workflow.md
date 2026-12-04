# Team Collaboration & Ownership Guide

Structured for a **4-member academic engineering & data science team** delivering a unified, maintainable product.

## 1. Module Ownership Matrix

| Role | Primary Ownership | Key Deliverables |
|---|---|---|
| **1. Data Engineer & Quality Lead** | `src/job_intel/data/`, `scripts/acquire_data.py`, `scripts/build_warehouse.py`, `notebooks/01`–`02` | Pinned ingestion, canonicalizers, SQLite FTS5 warehouse, `docs/data_audit_report.md` |
| **2. ML & NLP Lead** | `src/job_intel/ml/`, `scripts/train_models.py`, `notebooks/03`–`04` | Company-grouped CV pipelines, ablations, hybrid BM25/LSA search, `models/registry.json` |
| **3. Backend & MLOps Lead** | `src/job_intel/api/`, `src/job_intel/config.py`, `scripts/run_app.py`, `Dockerfile`, `docker-compose.yml`, `README.md` | Versioned `/api/v1/*` REST API, Pydantic v2 contracts, portable config & Docker packaging |
| **4. Frontend & QA/Integration Lead** | `src/job_intel/web/`, `tests/`, `docs/` | 5 accessible Jinja2/Vanilla-JS pages, loading/error/empty states, `pytest` + browser verification |

## 2. Shared Interface Contracts
- **Data Contract:** `data/processed/jobs_clean.parquet` and `data/processed/jobs.db` schemas are owned by `src/job_intel/data/warehouse.py` and verified by `tests/test_data_cleaning.py`.
- **ML Artifact Contract:** Every saved artifact in `models/` is consumed exclusively via typed loaders/predictors in `src/job_intel/ml/` and logged in `models/registry.json`.
- **API Contract:** Backend routes (`src/job_intel/api/app.py`) and frontend `fetch()` calls (`src/job_intel/web/static/app.js`) bind to `src/job_intel/api/schemas.py` and FastAPI's `/openapi.json`.

## 3. Git Workflow
1. Branch from `main` using descriptive prefixes (`feat/data-pipeline`, `feat/ml-salary`, `fix/api-search`).
2. Never commit `.venv/`, `.env`, `data/raw/*.parquet`, `data/processed/*.parquet`, `data/processed/*.db`, or `models/*.joblib`/`*.npz` (enforced by `.gitignore`).
3. Keep `AGENTS.md` updated whenever architectural boundaries or commands change.

## 4. Definition of Done
A feature or module is complete only when:
1. `ruff check src scripts tests` and `ruff format --check src scripts tests` pass with zero errors.
2. `pytest` passes all unit, ML pipeline, retrieval, API contract, and E2E tests.
3. Affected notebooks execute cleanly top-to-bottom via `nbclient` with zero cell failures.
4. No fabricated metrics, placeholder UI stats, or machine-specific absolute paths exist.

