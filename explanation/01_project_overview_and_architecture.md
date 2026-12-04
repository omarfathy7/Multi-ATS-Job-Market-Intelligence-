# 01 — Project Overview, Objectives & Architecture

This document explains what the **Multi-ATS Job Market Intelligence Platform** aims to solve, what it deliberately avoids doing, why each technology was chosen, and how the codebase fits together into a single portable Python application.

---

## 1. Project Purpose & Objectives

Job market data pulled from multiple Applicant Tracking Systems (ATS platforms such as Workday, Greenhouse, Lever, iCIMS, and Oracle) is notoriously inconsistent: country names vary (`"USA"` vs `"United States"`), hourly wages mix with annual salaries, LLM-extracted fields sometimes land in the wrong column, and large employers post hundreds of nearly identical jobs.

This platform turns a **pinned static cross-ATS snapshot (`112,816` postings, June 2026)** into an honest, reproducible analytics and decision-support system with five concrete objectives:

1. **Programmatic Data Integrity:** Automatically audit the raw Parquet snapshot, remove verified column-shifted/corrupted fields (`7` columns), canonicalize locations/work models/skills, and prevent ML data leakage.
2. **Market & Skills Intelligence:** Precompute accurate compensation distributions, geographic breakdowns, Pointwise Mutual Information (PMI) skill co-occurrence networks, and unsupervised `KMeans (k=19)` skill clusters.
3. **Fair Compensation & Seniority Estimation:** Predict annualized USD pay (with uncertainty intervals and interpretable drivers) and 5-tier seniority levels using **company-grouped** train/test splits so unseen employers are evaluated honestly.
4. **Role Discovery & Skill-Gap Analysis:** Provide fast full-text SQL filtering (SQLite FTS5) alongside similarity search that compares a user's current skills against top-matched job postings to surface high-leverage missing skills.
5. **Reproducible End-to-End Serving:** Expose validated Pydantic v2 REST endpoints (`/api/v1/*`) and 5 interactive HTML views without heavy enterprise infrastructure or separate frontend build pipelines.

### Explicit Non-Goals (Crucial Scope Boundary)

Every web page displays a **Snapshot Scope** banner attributing the dataset to NextGig (`CC BY 4.0`). This platform is **not** a live job board:
- The source dataset contains **zero apply URLs**.
- `date_posted` is **80.7% missing** and contains noisy future timestamps (up to `2027-09-01`), making time-series trend forecasting scientifically invalid.
- Because `industry` is missing in **93.5%** of rows, supervised `industry` classification across the full corpus is avoided; instead, **skill-based clustering** recovers latent occupational families (`k=19`).

---

## 2. Architecture & Component Flow

Rather than splitting the system into separate microservices (an API container, a database server, a React frontend server, and a vector database), the project uses a **clean modular monolith** built around one shared package: `src/job_intel/`.

Why? Notebooks (`notebooks/`), CLI scripts (`scripts/`), automated tests (`tests/`), and the live web server (`api/app.py`) all import the **exact same Python functions**, guaranteeing zero drift between exploratory analysis and production inference.

```mermaid
flowchart TD
  accTitle: Modular Package Architecture of job_intel
  accDescr: Shows shared config, data, ml, api, and web modules inside src/job_intel consumed by scripts, notebooks, and tests.
  CFG["configs/settings.json + config.py"] --> DATA["job_intel.data (ingest, cleaning, warehouse)"]
  CFG --> ML["job_intel.ml (features, salary, seniority, skills_and_search, benchmark)"]
  DATA -->|"jobs_clean.parquet + jobs.db + analytics_summary.json"| ML
  DATA -->|"SQLite FTS5 + summary JSON"| API["job_intel.api (schemas.py, app.py)"]
  ML -->|"joblib pipelines + .npz search matrices + registry.json"| API
  API -->|"Jinja2 context + /api/v1 JSON"| WEB["job_intel.web (5 templates, app.js, Chart.js)"]
  CLI["scripts/*.py"] --> DATA
  CLI --> ML
  CLI --> API
  NB["notebooks/01..04"] -.->|"imports without duplicating logic"| DATA
  NB -.-> ML
```

### Directory Responsibilities

- [`configs/settings.json`](../configs/settings.json): Central declarative settings (pinned Hugging Face commit SHA, salary bounds, quarantined/sparse column lists, country & work-model normalization maps, random seed `42`, and ML grid parameters).
- [`src/job_intel/config.py`](../src/job_intel/config.py): Resolves paths portably (via `JOB_INTEL_*` environment variables or repository relative paths) and loads `AppSettings`.
- [`src/job_intel/data/`](../src/job_intel/data/): Data acquisition (`ingest.py`), deterministic cleaning (`cleaning.py`), and dual Parquet/SQLite FTS5 storage (`warehouse.py`).
- [`src/job_intel/ml/`](../src/job_intel/ml/): Leakage-safe preprocessing (`features.py`), salary modeling (`salary.py`), seniority modeling (`seniority.py`), retrieval/PMI/clustering (`skills_and_search.py`), and systematic multi-model benchmarking (`benchmark.py`).
- [`src/job_intel/api/`](../src/job_intel/api/) & [`src/job_intel/web/`](../src/job_intel/web/): Typed FastAPI REST endpoints, startup state loader (`AppState`), Jinja2 templates, vanilla CSS/JS, and Chart.js visualizations.

---

## 3. Technology Stack & Engineering Rationale

Every dependency in [`requirements.txt`](../requirements.txt) exists to earn its keep without unnecessary operational complexity:

| Layer | Chosen Technology | Rejected Alternative | Why This Choice Matters Here |
|---|---|---|---|
| **Tabular Storage** | `pandas` + `pyarrow` Parquet | Spark / Postgres / DuckDB | `112,816` rows (~40 MB Parquet) fits effortlessly in RAM; Parquet preserves column types compactly while zero-install stdlib `sqlite3` handles concurrent read queries. |
| **Keyword Search** | SQLite built-in `FTS5` (BM25) | Elasticsearch / OpenSearch | Ships inside Python's standard library, supports fast prefix/token queries and multi-filter SQL `JOIN`s in one single-file `jobs.db` with zero daemon processes. |
| **ML & Pipelines** | `scikit-learn` + `lightgbm` | PyTorch / Transformers fine-tuning | Sparse n-gram TF-IDF + one-hot metadata pipelines train in 12–61s on CPU, resist overfitting on tabular text, and expose interpretable linear weights. |
| **Semantic / Hybrid IR** | `scikit-learn` CSR TF-IDF + `TruncatedSVD` (`.npz`) | Managed vector DB (Pinecone / Qdrant) | An in-memory `63.47 MB` sparse CSR matrix + `27.54 MB` dense `float32` LSA-64 matrix ranks `112,816` postings in ~40–45 ms with zero network hops. |
| **API & Contracts** | `FastAPI` + `Pydantic v2` + `Uvicorn` | Flask + manual dict validation | Automatic schema enforcement (`422` on invalid inputs), interactive OpenAPI docs, and clean async-capable Python serving. |
| **Frontend UI** | `Jinja2` SSR + Vanilla CSS/JS + `Chart.js` CDN | React / Next.js + `npm` / `node_modules` | Eliminates JavaScript build toolchains and Node version headaches while supporting server-rendered KPIs, progressive table fallbacks, and live fetch updates. |
| **Quality Assurance** | `pytest`, `ruff`, `nbclient` | Manual notebook-only checks | Enforces consistent formatting/linting, automated synthetic E2E testing, and top-to-bottom notebook execution without hidden cell state. |

---

## 4. Important Configuration Code Elements (`config.py`)

[`src/job_intel/config.py`](../src/job_intel/config.py) ensures the project runs identically on Windows laptops, Linux CI runners, and Docker containers with **zero hardcoded machine paths** (like `D:\...`).

### Example 1: Frozen Application Settings & Path Resolution

```python
@dataclass(frozen=True)
class AppSettings:
    root_dir: Path
    data_dir: Path
    models_dir: Path
    config_path: Path
    host: str
    port: int
    log_level: str
    config: dict[str, Any]
```
- **What it does:** Bundles every directory path (`raw_parquet_path`, `clean_parquet_path`, `sqlite_db_path`, `registry_path`, etc.) and parsed `settings.json` dictionary into an immutable (`frozen=True`) Python object.
- **Why it is needed:** Immutability prevents functions from accidentally mutating global paths mid-run, while `@property` accessors compute exact file locations relative to `JOB_INTEL_ROOT` or `JOB_INTEL_DATA_DIR`.

### Example 2: Cached Settings Singleton (`get_settings`)

```python
@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    ...
```
- **What it does:** Reads environment variables and parses `configs/settings.json` once, caching the resulting `AppSettings` object for reuse across modules (or clearing cleanly in tests with `get_settings.cache_clear()`).
- **Why it is needed:** Repeatedly parsing JSON and resolving directories inside API requests or tight loops would waste I/O; caching makes every subsequent `get_settings()` call instantaneous while preserving test isolation via pytest `tmp_path` overrides (`temp_settings` fixture).

---

**Next:** [02 — Dataset, EDA & Deterministic Cleaning](./02_dataset_eda_and_cleaning.md)

