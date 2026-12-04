FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    JOB_INTEL_HOST=0.0.0.0 \
    JOB_INTEL_PORT=8000

WORKDIR /app

# libgomp1 is required by LightGBM at runtime on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt README.md ./
COPY configs ./configs
COPY src ./src
COPY scripts ./scripts

RUN pip install --no-cache-dir \
    "fastapi>=0.115,<1.0" \
    "httpx>=0.27,<1.0" \
    "jinja2>=3.1,<4.0" \
    "lightgbm>=4.5,<5.0" \
    "opentelemetry-api>=1.44.0,<1.46.0" \
    "pandas>=2.2,<3.0" \
    "pyarrow>=18.0,<25.0" \
    "rank-bm25>=0.2.2,<1.0" \
    "scikit-learn>=1.5,<2.0" \
    "uvicorn>=0.30,<1.0" \
    && pip install --no-deps --no-cache-dir -e .

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data/raw /app/data/interim /app/data/processed /app/models \
    && chown -R appuser:appuser /app

# Bake runtime warehouse and trained model artifacts for self-contained container deployment (e.g. Azure Container Apps)
COPY --chown=appuser:appuser \
    data/processed/jobs.db \
    data/processed/analytics_summary.json \
    ./data/processed/

COPY --chown=appuser:appuser \
    models/registry.json \
    models/salary_pipeline.joblib \
    models/level_pipeline.joblib \
    models/retrieval_index.npz \
    models/retrieval_vectorizer.joblib \
    models/retrieval_tfidf.npz \
    ./models/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3)" || exit 1

CMD ["python", "scripts/run_app.py"]

