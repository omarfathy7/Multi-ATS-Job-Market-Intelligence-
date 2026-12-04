# Multi-ATS Job Market Intelligence Platform

An academic, production-minded end-to-end Machine Learning and job-market analytics platform built on the **June 2026 Multi-ATS Job Postings Snapshot** (`NextGig-Rocks/global-job-postings-multi-ats`, CC BY 4.0).

> **Scope & Attribution Notice:** This dataset is a point-in-time June 2026 research snapshot containing **112,816 postings across 23 Applicant Tracking Systems (ATS)** and **13,412 companies**. It contains **no apply links/URLs** and sparse/noisy posting dates (`80.7%` missing), so it is **not a live job board** and does not perform time-series forecasting. All data is sourced from [NextGig](https://www.nextgig.rocks) under **CC BY 4.0**.

---

## Core Capabilities

1. **Deterministic Data Engineering & Quality Audit (`src/job_intel/data/`)**
   - Pinned Hugging Face Parquet acquisition with SHA-256 verification.
   - Quarantines 7 verified column-shifted/corrupted LLM-parsed columns (`salary_type`, `pay_frequency`, `bonus`, `equity`, `on_target_earnings`, `work_authorization_requirements`, `security_clearance`).
   - Canonicalizes country aliases (`540` raw → `457` clean, recovering `74,093` authoritative US postings and `71,754` parsed 2-letter US states), normalizes `work_model` & `skills_required` JSON lists (`53,460` canonical skills), and normalizes clean annualizable USD salaries (`44,017` authoritative rows; reconciled from an initial exploratory raw count of `44,055` after excluding `38` half-zero/inverted salary pairs).
   - Builds `data/processed/jobs_clean.parquet`, `data/processed/jobs.db` (SQLite + FTS5 full-text index), `data/processed/analytics_summary.json`, and `docs/data_audit_report.md`.

2. **Leakage-Controlled Machine Learning (`src/job_intel/ml/`)**
   - **Annualized USD Compensation Prediction:** Company-grouped (`GroupShuffleSplit` + 5-fold `GroupKFold`) regression inside `TransformedTargetRegressor(log1p/expm1)` with `$`-digit leakage scrubbing and `pay_basis` ablation.
   - **Seniority / Job-Level Classification:** `StratifiedGroupKFold` multi-class classification (`Intern`, `Entry`, `Mid`, `Senior`, `Leadership`) with title-keyword-masking ablation.
   - **Skills Intelligence & Clustering:** Canonical PMI co-occurrence network and `TruncatedSVD(30) + KMeans` occupational skill clusters selected via cosine Silhouette and Calinski-Harabasz evaluation.
   - **Hybrid Job Similarity & Skill-Gap Engine:** Sparse TF-IDF + `TruncatedSVD(64)` dense embeddings + `BM25Okapi` benchmarking across all 112,816 postings.

3. **Unified FastAPI Backend & Web Application (`src/job_intel/api/`, `src/job_intel/web/`)**
   - Versioned `/api/v1/*` JSON REST endpoints with Pydantic v2 contracts and interactive OpenAPI docs at `/docs`.
   - 5 server-rendered Jinja2 + Vanilla JS/Chart.js views (`Overview`, `Salaries`, `Skills & Clusters`, `Search & Skill Gap`, `ML Predictor & Models`) with offline-resilient chart fallbacks.

---

## Quickstart (Portable Local Setup)

### Prerequisites
- Python **3.12+** (or 3.11+)
- ~2 GB free disk space for dependencies, raw/processed data, and model artifacts

### 1. Create Environment & Install Dependencies
```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
pip install --no-deps -e .
```
Optionally copy `.env.example` to `.env` if overriding default ports or relative paths.

### 2. Run Data, Warehouse & ML Pipelines
```bash
python scripts/acquire_data.py
python scripts/build_warehouse.py
python scripts/train_models.py
```

### 3. Start the Web Application
```bash
python scripts/run_app.py
```
Open `http://127.0.0.1:8000` in your browser (`http://127.0.0.1:8000/docs` for Swagger API docs).

---

## Running Tests, Linting & Notebooks

```bash
ruff check src scripts tests
ruff format --check src scripts tests
pytest -v
```

Execute the 4 academic notebooks in `notebooks/` sequentially via `nbclient` or JupyterLab after running `build_warehouse.py` and `train_models.py`.

---

## Docker Execution (User-Managed)

A portable `Dockerfile` and `docker-compose.yml` are prepared at the repository root (mounting local `./data` and `./models` directories). Build and run with:

```bash
# Ensure local data & models exist first (or run pipeline locally before mounting)
docker compose up --build
```
Then open `http://localhost:8000` (`HEALTHCHECK` polls `/api/v1/health`).

### Troubleshooting Docker
- **503 errors on `/api/v1/*` inside container:** Ensure `scripts/acquire_data.py`, `scripts/build_warehouse.py`, and `scripts/train_models.py` were executed so `./data/processed/jobs.db` and `./models/*.joblib` exist in the mounted volumes.
- **Port conflict:** Override `JOB_INTEL_PORT=8080` in `.env` before starting Compose.

---

## Project Structure & Documentation
- [`AGENTS.md`](./AGENTS.md) — Single source of truth for engineering, ML, and dataset rules
- [`docs/architecture.md`](./docs/architecture.md) — System architecture, storage rationale, and leakage guards
- [`docs/data_audit_report.md`](./docs/data_audit_report.md) — Programmatic data quality & bias report
- [`docs/ml_evaluation_report.md`](./docs/ml_evaluation_report.md) — Grouped CV, held-out, and ablation benchmarks
- [`docs/team_and_workflow.md`](./docs/team_and_workflow.md) — 4-role academic team ownership & Definition of Done

