# 06 — FastAPI Backend, Frontend UI & Quality Assurance

This guide explains how the offline warehouse (`jobs.db`, `analytics_summary.json`) and serialized models (`salary_pipeline.joblib`, `level_pipeline.joblib`, `retrieval_*`) are served cleanly via FastAPI, Pydantic v2, Jinja2 templates, and Chart.js—and how automated tests verify the entire stack.

---

## 1. FastAPI Application & Startup State (`app.py`, `schemas.py`)

Rather than reloading gigabytes or disk artifacts on every HTTP request, [`create_app()`](../src/job_intel/api/app.py) initializes one `AppState` container on startup via `AppState.load(settings)`:
- Attaches the `jobs.db` SQLite FTS5 warehouse path for low-latency filtered queries.
- Loads `analytics_summary.json` and `registry.json` into memory so overview KPIs and benchmark comparisons return immediately.
- Unpickles `salary_pipeline.joblib` and `level_pipeline.joblib` once into RAM.
- Initializes `HybridSearchEngine(models_dir, sqlite_db_path)` with the precomputed sparse CSR matrix (`63.47 MB`) and dense LSA matrix (`27.54 MB`).

```mermaid
sequenceDiagram
  accTitle: Request Lifecycle Through FastAPI AppState and HybridSearchEngine
  accDescr: Shows browser interaction hitting Jinja2 page render and live JSON API endpoints backed by SQLite FTS5 and in-memory ML pipelines.
  participant U as "Browser (Jinja2 + app.js)"
  participant API as "FastAPI (/api/v1/*)"
  participant ST as "AppState (RAM Models + JSON)"
  participant DB as "SQLite FTS5 (jobs.db)"
  U->>API: GET /salaries (initial load)
  API->>ST: Read analytics_summary.json
  API-->>U: Render salaries.html (KPIs + fallback tables)
  U->>API: POST /api/v1/predict/salary {title, skills, us_state}
  API->>ST: Validate SalaryPredictRequest -> salary_pipeline.predict()
  API-->>U: 200 JSON {predicted_annual_usd, interval_80_low_usd, interval_80_high_usd}
  U->>API: POST /api/v1/search/similar {query_text, user_skills, top_k}
  API->>DB: SQLite candidate filter (country, work_model, job_level)
  DB-->>ST: Matching job_ids
  ST-->>API: Cosine similarity ranking + skill_gap + matched_salary_summary
  API-->>U: 200 JSON SimilarSearchResponse
```

### Complete REST API Surface (`/api/v1/*`) & Pydantic Contracts ([`schemas.py`](../src/job_intel/api/schemas.py))

All JSON payloads use strict Pydantic v2 models (`HealthResponse`, `JobSearchItem`, `JobSearchResponse`, `SimilarSearchRequest`, `SkillGapItem`, `SimilarSearchResponse`, `SalaryPredictRequest`, `SalaryPredictResponse`, `SeniorityPredictRequest`, `SeniorityPredictResponse`), automatically returning HTTP `422 Unprocessable Entity` on invalid requests (for example, `{"title": ""}`).

| Method & Route | Purpose | Key Parameters / Contract Fields |
|---|---|---|
| `GET /api/v1/health` | Service readiness probe & Docker `HEALTHCHECK` | Returns `HealthResponse`: `warehouse_ready`, `models_loaded` (`salary_model`, `seniority_model`, `hybrid_search`) |
| `GET /api/v1/models` | Serve full CV & held-out benchmark metadata | Returns `registry.json` (`salary_model`, `seniority_model`, `retrieval_and_skills`, `final_benchmark`) |
| `GET /api/v1/analytics/overview` | Market KPIs with optional live filters | Supports `?country=...&work_model=...`; returns `filtered` flag & dynamically recomputed stats |
| `GET /api/v1/analytics/salaries` | Salary histogram, level/work-model/state breakdowns | Supports `?pay_basis=hourly` or `yearly` filtering directly against `jobs.db` |
| `GET /api/v1/analytics/skills` | Top skills, `19` skill clusters, & PMI co-occurrence lookup | Supports `?q=Python`; returns `search_matches` and PMI partner list across all `350` tracked skills |
| `GET /api/v1/jobs/search` | SQLite FTS5 keyword search + faceted filtering | Accepts `q`, location/work-model/salary filters, `limit`, `offset`; returns `JobSearchResponse` (`total`, `items`) |
| `POST /api/v1/search/similar` | Ranked role similarity & missing-skill gap report | Validates `SimilarSearchRequest` (`query_text`, `user_skills`, `top_k`); returns `SimilarSearchResponse` (`results`, `skill_gap`) |
| `POST /api/v1/predict/salary` | Real-time annualized USD pay + 80% interval | Validates `SalaryPredictRequest` (`title`, `skills`, `us_state`, etc.); returns `SalaryPredictResponse` |
| `POST /api/v1/predict/level` | Real-time 5-tier seniority probability distribution | Validates `SeniorityPredictRequest` (`title`, `skills`); returns `SeniorityPredictResponse` (`predicted_level`, `probabilities`) |

### Important Code Example (`test_api_and_e2e.py` Contract Verification)

```python
app = create_app(temp_settings)
with TestClient(app) as client:
    res = client.post(
        "/api/v1/predict/salary",
        json={"title": "Senior Engineer", "skills": ["Python", "SQL"], "us_state": "TX"},
    )
    assert res.status_code == 200
    assert res.json()["predicted_annual_usd"] >= 15000.0
```
- **What it does:** Spins up the real FastAPI app in memory against isolated test fixtures using `TestClient` (zero network port binding required) and confirms full validation + feature preprocessing + Ridge `expm1` prediction.
- **Why it is needed:** Catches serialization breaks, schema drift between `schemas.py` and `salary.py`, or missing model artifacts before any code touches production.

---

## 2. Frontend Architecture: Server-Rendered Jinja2 + Vanilla JS

The web UI lives in [`src/job_intel/web/`](../src/job_intel/web/) (`templates/` + `static/styles.css` + `static/app.js`). By rendering HTML with Jinja2 and enhancing it via vanilla JS and Chart.js CDN, the platform avoids `npm`, React toolchains, and build artifacts entirely.

### The 5 Interactive Pages

| Route | Template | Core Interactive Functionality |
|---|---|---|
| `/` | [`overview.html`](../src/job_intel/web/templates/overview.html) | Market scope KPIs (`112,816` postings, `23` ATS, `13,412` companies), country/work-model filters, top skills bar chart & table |
| `/salaries` | [`salaries.html`](../src/job_intel/web/templates/salaries.html) | `hourly` vs `yearly` segmented view, 10-bin histogram, seniority & US state compensation comparisons (disclosing MNAR bias) |
| `/skills` | [`skills.html`](../src/job_intel/web/templates/skills.html) | Full **`350`-skill searchable PMI dropdown/filter** (`#pmi-filter` + `Inspect PMI`), co-occurrence partner table, and `19` promoted KMeans clusters |
| `/search` | [`search.html`](../src/job_intel/web/templates/search.html) | Side-by-side **SQLite FTS5 keyword search** and **Hybrid TF-IDF + LSA similarity search** with skill-gap badges |
| `/predict` | [`predict.html`](../src/job_intel/web/templates/predict.html) | Live salary + seniority estimator forms (`80%` interval + class probability bars) paired with full **Final Benchmark** comparison tables |

### Reliability & Chrome QA Hardening
- **Zero Fake Data & Progressive Fallbacks:** Every page renders server-verified HTML tables and displays explicit loading, error, and empty states in `app.js`—never hardcoded dummy figures.
- **Global Snapshot Disclosure (`base.html`):** Every view renders the **Snapshot Scope** banner attributing the June 2026 NextGig dataset (`CC BY 4.0`) plus an inline SVG favicon (eliminating browser `404` console noise).
- **Chart.js Horizontal Category Axis & Benchmark Polish:** Horizontal bar charts configure Chart.js v4 `category` axes cleanly, `/skills` exposes all `350` PMI skills via `#pmi-filter` + `Inspect PMI`, and `/predict` renders the full benchmark suite (`salary_regression`, `seniority_classification`, `job_retrieval`, and `skills_clustering_followup`) rather than legacy partial summaries.

---

## 3. Testing Strategy & Quality Gates (`tests/`)

The automated suite in [`tests/`](../tests/) builds realistic synthetic Edge-Case DataFrames (`sample_raw_df` and `temp_settings` in [`conftest.py`](../tests/conftest.py)) so **all `9` tests execute offline in seconds** inside isolated temporary directories without touching the real 112k Parquet warehouse or production models.

| Test File | Test Functions | What They Prove |
|---|---|---|
| [`test_data_cleaning.py`](../tests/test_data_cleaning.py) | `test_country_and_state_canonicalization`<br>`test_skill_and_work_model_canonicalization`<br>`test_leakage_scrubbing_and_seniority_masking`<br>`test_clean_postings_pipeline_and_sqlite_fts` | Country/state alias folding, NFKC hyphen cleanup, JSON error counting, `[COMP_REDACTED]`/`[LEVEL_MASKED]`, quarantine removal, hourly×2080 bounds, FTS5 quoting (`"C++" "Python"`) |
| [`test_ml_models.py`](../tests/test_ml_models.py) | `test_salary_and_seniority_pipelines_roundtrip` | End-to-end training on synthetic company-grouped data, artifact saving, bounded salary intervals, normalized seniority probabilities (`sum ≈ 1.0`) |
| [`test_retrieval.py`](../tests/test_retrieval.py) | `test_hybrid_retrieval_and_skill_gap` | Warehouse + TF-IDF/LSA/clustering training, query ranking accuracy, exact exclusion of canonical user skills (`"Python"`) from `skill_gap` |
| [`test_validation_and_edges.py`](../tests/test_validation_and_edges.py) | `test_validation_rejects_quarantined_and_out_of_bounds`<br>`test_sqlite_query_filters_and_pagination` | Hard rejection (`ValueError`) on re-injected `bonus`, invalid `work_model`, out-of-bounds pay, bad `job_id`; pagination + safe punctuation fallback (`"!!! ???"`) |
| [`test_api_and_e2e.py`](../tests/test_api_and_e2e.py) | `test_full_e2e_pipeline_api_and_pages` | Full raw->warehouse->ML->FastAPI `TestClient` chain across `/api/v1/*`, `422` validation errors, and all 5 HTML SSR pages (`"Snapshot Scope"` check) |

### Full Verification Gate Before Delivery
1. `ruff check src scripts tests` — static linting across all `27` Python files.
2. `ruff format --check src scripts tests` — deterministic formatting verification.
3. `pytest` — all `9` unit, ML, retrieval, validation, and FastAPI E2E tests pass.
4. `nbclient` top-to-bottom execution across all `4` notebooks (`01`–`04`) — `0` cell errors.
5. Live Chrome browser verification across `/`, `/salaries`, `/skills`, `/search`, and `/predict` — `0` console errors and `0` broken assets.

---

**Next:** [07 — Deployment, Reproducibility & Operations](./07_deployment_reproducibility_and_ops.md)

