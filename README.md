# Multi-ATS Job Market Intelligence Platform

An academic, production-minded end-to-end Machine Learning, retrieval, and analytics platform built on the **June 2026 Multi-ATS Job Postings Snapshot** (`NextGig-Rocks/global-job-postings-multi-ats`, CC BY 4.0, pinned SHA `fc9787e07b2a9b5f11a470c503c36e854abd6378`).

> **Scope & Attribution Notice:** This dataset is a point-in-time June 2026 research snapshot containing **112,816 postings across 23 Applicant Tracking Systems (ATS)** and **13,412 companies**. It contains **no apply links/URLs** and sparse/noisy posting dates (`80.7%` missing), so it is **not a live job board** and does not perform time-series forecasting. All source data is attributed to [NextGig](https://www.nextgig.rocks) under **CC BY 4.0**.

---

## Live Deployment (Azure Container Apps)

- **Web App:** <https://ca-job-intel.lemonground-bb2ff3c0.italynorth.azurecontainerapps.io/>
- **Health Endpoint:** <https://ca-job-intel.lemonground-bb2ff3c0.italynorth.azurecontainerapps.io/api/v1/health> (`status: "ok"`, `warehouse_ready: true`, `total_postings: 112816`)
- **Interactive OpenAPI Docs:** <https://ca-job-intel.lemonground-bb2ff3c0.italynorth.azurecontainerapps.io/docs>
- **Deployment Guide:** See [`docs/AZURE_DEPLOYMENT.md`](./docs/AZURE_DEPLOYMENT.md) for container packaging, embedded assets, and troubleshooting.

---

## Core Capabilities & Verified Benchmarks

1. **Deterministic Data Engineering & Quality Audit (`src/job_intel/data/`)**
   - Pinned Hugging Face Parquet ingestion (`39.79 MB`) with SHA-256 checksum verification (`b80c4d54...`).
   - Hard-drops `7` verified column-shifted/corrupted LLM-parsed columns (`salary_type`, `pay_frequency`, `bonus`, `equity`, `on_target_earnings`, `work_authorization_requirements`, `security_clearance`).
   - Canonicalizes country aliases (`540` raw → `457` clean, recovering `74,093` authoritative US postings and `71,754` parsed 2-letter US states), normalizes `work_model` & `skills_required` JSON lists (`71,877` raw → `53,460` canonical skills across `80,250` tagged rows), and normalizes clean annualizable USD salaries (`44,017` authoritative rows: `17,294` yearly + `26,723` hourly `× 2,080`, median `$57,000`).
   - Builds `data/processed/jobs_clean.parquet`, `data/processed/jobs.db` (SQLite + FTS5 BM25 index + `skill_stats`), `data/processed/analytics_summary.json`, and `docs/data_audit_report.md`.

2. **Leakage-Controlled Machine Learning (`src/job_intel/ml/`)**
   - **Salary Regression (`44,017` rows, `GroupKFold` by `company_name`, `$`-scrubbed, no `pay_basis`):** Winner **`ridge`** (`0.2688 ± 0.0123` CV RMSLE; untouched held-out test `RMSLE = 0.2753`, `R²(log) = 0.7623`, `MdAE = $8,821.12`, `Within ±20% = 62.16%`) wrapped in `TransformedTargetRegressor(log1p/expm1)` with empirical 80% prediction intervals.
   - **Seniority Classification (`57,410` labeled rows, `StratifiedGroupKFold` across `Intern`, `Entry`, `Mid`, `Senior`, `Leadership`):** Winner **`lightgbm_balanced`** (`0.6928 ± 0.0097` CV Macro-F1; held-out test `Macro-F1 = 0.7197`, `Balanced Acc = 0.7858`; title-keyword-masked ablation `Macro-F1 = 0.6532`).
   - **Skills Intelligence (`80,220` multi-skill postings):** PMI co-occurrence across the top `350` skills and exact **`KMeans (k=19)`** over L2-normalized `SVD(30)` skill profiles (`0.3190 ± 0.0055` dev CV Silhouette; untouched test `Cosine Silhouette = 0.3349`, `Calinski-Harabasz = 501.7`).
   - **Job Similarity Search & Skill Gap (`112,816` postings):** Benchmarked `11` TF-IDF, dense LSA-64, hybrid, and `BM25Okapi` rankers on title-masked queries; strict dev CV promoted **`tfidf_uniform`** (`0.6897 ± 0.0981` CV MRR@10; held-out test `MRR@10 = 0.7336`, `Recall@10 = 0.8900`, `nDCG@10 = 0.7565` at `40.54 ms/query`) alongside real-time skill-gap recommendations.

3. **FastAPI Backend & Web Application (`src/job_intel/api/`, `src/job_intel/web/`)**
   - **5 SSR Views:** `/` (Overview), `/salaries` (Compensation & MNAR Bias), `/skills` (PMI Network for all `350` tracked skills & `19` Clusters), `/search` (SQLite FTS5 + Cosine Role Search & Skill Gap), and `/predict` (Live Estimator & Full Benchmark Tables).
   - **Technology Stack:** Python 3.12+, `pandas`, `pyarrow`, stdlib `sqlite3` (FTS5), `scikit-learn`, `lightgbm`, `rank-bm25`, `fastapi`, `pydantic` v2, `uvicorn`, `jinja2`, Vanilla CSS/JS, and Chart.js (with accessible HTML fallbacks; zero `npm` build steps).

---

## API Reference (`/api/v1/*`)

| Method & Route | Description |
|---|---|
| `GET /api/v1/health` | Service readiness, SQLite warehouse status, loaded ML/search flags, and snapshot count |
| `GET /api/v1/models` | Persisted `models/registry.json` metadata, CV comparisons, test metrics, and ablations |
| `GET /api/v1/analytics/overview` | Market KPIs, ATS/country/work-model/seniority distributions (`?country=`, `?work_model=`) |
| `GET /api/v1/analytics/salaries` | Salary histogram, US state/level/work-model quantiles (`?pay_basis=`, `?job_level=`) |
| `GET /api/v1/analytics/skills` | Demand/pay rankings, `19` skill clusters, SQLite skill search (`?q=`), PMI lookup (`?skill=`) |
| `GET /api/v1/jobs/search` | Paginated SQLite FTS5 keyword search + country/ATS/work-model/level/USD filters |
| `POST /api/v1/search/similar` | Ranked role similarity (`tfidf_uniform` / optional blend), `skill_gap`, & matched salary stats |
| `POST /api/v1/predict/salary` | Predicted annualized USD pay, hourly equivalent, and empirical 80% interval |
| `POST /api/v1/predict/level` | Predicted seniority tier and per-class probability distribution |

---

## Quickstart (Local Setup)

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
*(Note: [`requirements.txt`](./requirements.txt), [`pyproject.toml`](./pyproject.toml), and [`Dockerfile`](./Dockerfile) pin `opentelemetry-api>=1.44.0,<1.46.0` for runtime compatibility with `fastapi==0.165.1`.)*
Optionally copy [`.env.example`](./.env.example) to `.env` if overriding default hosts, ports, or relative paths (`JOB_INTEL_*`).

### 2. Run Data, Warehouse, Training & Benchmark Pipelines
```bash
python scripts/acquire_data.py
python scripts/build_warehouse.py
python scripts/train_models.py

# Optional: reproduce full CV benchmark suite & k=12..24 clustering follow-up
python scripts/run_final_benchmark.py
python scripts/run_clustering_followup.py --finalize-k 19 --promote
```

### 3. Start the Web Application
```bash
python scripts/run_app.py
```
Open `http://127.0.0.1:8000` (`http://127.0.0.1:8000/docs` for Swagger OpenAPI docs).

---

## Running Tests, Linting & Notebooks

```bash
ruff check src scripts tests
ruff format --check src scripts tests
pytest -v
```

The `pytest` suite (`9` tests across `tests/`) uses synthetic isolated fixtures in [`tests/conftest.py`](./tests/conftest.py) and executes offline without modifying local production data. The `4` academic notebooks under [`notebooks/`](./notebooks/) execute top-to-bottom via `nbclient` after `build_warehouse.py` and `train_models.py`.

---

## Docker & Cloud Deployment (User-Managed)

The repository supports **two container execution modes** using [`Dockerfile`](./Dockerfile) and [`.dockerignore`](./.dockerignore):

1. **Self-Contained Image (Azure Container Apps / Standalone `docker run`):**
   `Dockerfile` bakes the `8` required runtime assets (`data/processed/jobs.db`, `analytics_summary.json`, `models/registry.json`, and the `5` `.joblib`/`.npz` model & search artifacts — `~335 MB` total, excluding raw/cleaned Parquets) cleanly inside `/app` under non-root `appuser`:
   ```bash
   docker build -t job-intel:aca .
   docker run -d --name job-intel-aca -p 8000:8000 job-intel:aca
   ```
2. **Local Development with Bind Mounts (Docker Compose):**
   [`docker-compose.yml`](./docker-compose.yml) overlays local `./data`, `./models`, and `./configs:ro` onto `/app`, letting you rebuild warehouses or retrain models locally without rebuilding the image:
   ```bash
   docker compose up --build
   ```

See [`docs/AZURE_DEPLOYMENT.md`](./docs/AZURE_DEPLOYMENT.md) for verified deployment architecture, health checks, and troubleshooting.

---

## Project Structure & Documentation
- [`AGENTS.md`](./AGENTS.md) — Single source of truth for engineering, ML, and dataset rules
- [`explanation/README.md`](./explanation/README.md) — Comprehensive beginner-friendly & defense-ready guide (`01`–`07`)
- [`docs/AZURE_DEPLOYMENT.md`](./docs/AZURE_DEPLOYMENT.md) — Azure Container Apps packaging, runtime assets, and troubleshooting
- [`docs/architecture.md`](./docs/architecture.md) — System architecture, storage rationale, and leakage guards
- [`docs/data_audit_report.md`](./docs/data_audit_report.md) — Programmatic data quality & bias report
- [`docs/ml_evaluation_report.md`](./docs/ml_evaluation_report.md) — Grouped CV, held-out, clustering sweep, and ablation benchmarks
- [`docs/team_and_workflow.md`](./docs/team_and_workflow.md) — 4-role academic team ownership & Definition of Done
