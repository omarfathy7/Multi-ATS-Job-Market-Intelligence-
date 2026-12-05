# Azure Container Apps Deployment Guide

This document records the verified container packaging, runtime configuration, live endpoint behavior, and troubleshooting notes for deploying the **Multi-ATS Job Market Intelligence Platform** to **Azure Container Apps (ACA)**.

---

## 1. Live Deployment Summary (Verified via HTTPS)

- **Public Base URL:** <https://ca-job-intel.lemonground-bb2ff3c0.italynorth.azurecontainerapps.io/>
- **Observed Region (from ACA FQDN):** `italynorth`
- **Health Endpoint:** `GET /api/v1/health` (port `8000`)
- **Verified `/api/v1/health` Response:**
  ```json
  {
    "status": "ok",
    "dataset_revision": "fc9787e07b2a9b5f11a470c503c36e854abd6378",
    "snapshot_label": "June 2026 Multi-ATS Snapshot",
    "warehouse_ready": true,
    "models_loaded": {
      "salary_model": true,
      "seniority_model": true,
      "hybrid_search": true
    },
    "total_postings": 112816
  }
  ```
- **Verified Live Endpoints (`200 OK`):** `/`, `/salaries`, `/skills`, `/search`, `/predict`, `/api/v1/models`, `/api/v1/analytics/overview`, `/api/v1/analytics/salaries`, `/api/v1/analytics/skills`, `/api/v1/jobs/search`, `/api/v1/search/similar`, `/api/v1/predict/salary`, `/api/v1/predict/level`, `/static/app.js`, and `/static/styles.css` (invalid payloads properly return HTTP `422`).

*(Note: Azure subscription resource-group names, ACR registry names, and scaling/replica limits are managed externally in Azure and are intentionally omitted rather than inferred.)*

---

## 2. Why Runtime Assets Are Baked Into the Container Image

In local development, [`docker-compose.yml`](../docker-compose.yml) bind-mounts `./data`, `./models`, and `./configs:ro` from disk. Cloud serverless containers on Azure Container Apps do not have access to a developer workstation's local filesystem unless explicitly configured with external volumes.

To keep deployment self-contained with sub-second startup and zero external storage dependencies:
- **[`.dockerignore`](../.dockerignore)** blocks all unnecessary/heavy files (`data/raw/`, `data/interim/`, `data/processed/jobs_clean.parquet` at `111.44 MB`, `.venv/`, `.env`, `.git/`, `exampls/`, `explanation/`, `notebooks/`, `tests/`, `docs/`) while explicitly allow-listing the `8` required runtime artifacts.
- **[`Dockerfile`](../Dockerfile)** copies those exact `8` runtime files directly into `/app/data/processed/` and `/app/models/` with `--chown=appuser:appuser` after creating `appuser`, preserving Docker build cache on earlier `apt-get` and `pip install` layers while avoiding duplicate `chown -R` layer bloat.

### Embedded Runtime Assets (`335.15 MB` Total)

| Path Inside Image (`/app/...`) | Local Size | Runtime Role |
|---|---:|---|
| `data/processed/jobs.db` | `263.79 MB` | SQLite 3 warehouse + `jobs_fts` FTS5 index + `skill_stats` |
| `data/processed/analytics_summary.json` | `0.49 MB` | Precomputed overview, salary quantiles, PMI & `19` clusters |
| `models/registry.json` | `0.10 MB` | Model metadata, CV benchmarks, ablations, & held-out metrics |
| `models/salary_pipeline.joblib` | `0.15 MB` | `TransformedTargetRegressor` + Ridge sparse pipeline |
| `models/level_pipeline.joblib` | `1.40 MB` | `LGBMClassifier` balanced seniority pipeline |
| `models/retrieval_index.npz` | `25.79 MB` | `float32` L2-normalized `SVD(64)` matrix + `job_ids` |
| `models/retrieval_vectorizer.joblib` | `2.90 MB` | 12k-vocab TF-IDF vectorizer + SVD/normalizer components |
| `models/retrieval_tfidf.npz` | `40.53 MB` | Sparse CSR TF-IDF matrix across `112,816` postings |

*(Raw Parquet `37.95 MB` and cleaned training Parquet `111.44 MB` are excluded from the runtime image.)*

---

## 3. Container Build, Runtime & Health Configuration

From [`Dockerfile`](../Dockerfile):
- **Base Image:** `python:3.12-slim` + `apt-get install -y --no-install-recommends libgomp1` (OpenMP runtime required by LightGBM).
- **Security:** Runs as non-root Linux user `appuser` (`USER appuser`).
- **Environment Defaults:**
  - `JOB_INTEL_HOST=0.0.0.0`
  - `JOB_INTEL_PORT=8000`
  - `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`, `PIP_NO_CACHE_DIR=1`
  - Override paths or log verbosity if needed via `JOB_INTEL_DATA_DIR`, `JOB_INTEL_MODELS_DIR`, `JOB_INTEL_CONFIG_PATH`, `JOB_INTEL_LOG_LEVEL` ([`.env.example`](../.env.example)).
- **Target Port & Probe:** Exposes port `8000` with built-in container `HEALTHCHECK`:
  `GET http://127.0.0.1:8000/api/v1/health` (`--interval=30s --timeout=5s --start-period=15s --retries=3`).
- **Entrypoint:** `CMD ["python", "scripts/run_app.py"]` launches Uvicorn serving `job_intel.api.app:app`.

---

## 4. Reproducing & Verifying Locally Before Any Cloud Push

### Step 1 — Ensure Runtime Assets Exist Locally
Run [`scripts/acquire_data.py`](../scripts/acquire_data.py), [`scripts/build_warehouse.py`](../scripts/build_warehouse.py), and [`scripts/train_models.py`](../scripts/train_models.py) first so `data/processed/` and `models/` contain all `8` artifacts.

### Step 2 — Build & Smoke-Test Without Volume Mounts
```powershell
docker build -t job-intel:aca .
docker run -d --name job-intel-aca-test -p 8000:8000 job-intel:aca
Start-Sleep -Seconds 3
docker logs job-intel-aca-test
(Invoke-RestMethod http://127.0.0.1:8000/api/v1/health) | ConvertTo-Json
docker rm -f job-intel-aca-test
```
Expected startup log:
`AppState loaded: db=True, salary=True, seniority=True, search=True`

*(Local `docker compose up --build` remains fully functional: [`docker-compose.yml`](../docker-compose.yml) overlays `./data`, `./models`, and `./configs` onto `/app`.)*

---

## 5. Issues Encountered & Troubleshooting Guide

| Symptom / Error | Verified Root Cause | Resolution |
|---|---|---|
| `docker build` fails at `RUN pip install`: `/bin/sh: 1: cannot open 1.0: No such file` | Unquoted `fastapi>=0.115,<1.0` specifiers inside shell-form `RUN` caused `/bin/sh` to treat `<1.0` as input file redirection | Quoted all version specifiers in [`Dockerfile`](../Dockerfile#L20-L31) |
| HTTP requests return `500` with `TypeError: get_logger() takes 1 positional argument...` in `fastapi/telemetry/_asgi.py` | Unpinned transitive `opentelemetry-api==1.46.0` broke `fastapi==0.165.1`'s positional `_logs.get_logger(...)` call | Pinned `"opentelemetry-api>=1.44.0,<1.46.0"` in [`Dockerfile`](../Dockerfile#L25), [`requirements.txt`](../requirements.txt#L10), and [`pyproject.toml`](../pyproject.toml#L17) (resolves cleanly to `1.45.3`) |
| `503 Service Unavailable` or `"warehouse_ready": false` on ACA | `.dockerignore` previously blocked `jobs.db` / `*.joblib` / `*.npz` and Azure had no local Compose mounts | Updated [`.dockerignore`](../.dockerignore) & [`Dockerfile`](../Dockerfile) to embed all `8` runtime assets |
| `OSError: libgomp.so.1: cannot open shared object file` on LightGBM load | `python:3.12-slim` omits GNU OpenMP shared library by default | Installed `libgomp1` via `apt-get` in [`Dockerfile`](../Dockerfile#L12) |
| Post-deployment review code fixes not yet live on Azure | Local bug fixes in `src/job_intel/` (`search_similar` zero-match schema fix, filtered overview/salary analytics, lowercase `us_state` normalization, dynamic `/skills` subtitle) run locally until a new image revision is built and pushed to ACR/ACA | Rebuild image, push new tag to your Azure registry, and update the Container App revision when ready |

