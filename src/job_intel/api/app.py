"""FastAPI application serving /api/v1 JSON endpoints and Jinja2 web views."""

from __future__ import annotations

import json
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from job_intel.config import AppSettings, get_logger, get_settings
from job_intel.data.warehouse import query_jobs
from job_intel.ml.salary import load_salary_bundle, predict_salary
from job_intel.ml.seniority import load_seniority_bundle, predict_seniority
from job_intel.ml.skills_and_search import HybridSearchEngine

from .schemas import (
    HealthResponse,
    JobSearchResponse,
    SalaryPredictRequest,
    SalaryPredictResponse,
    SeniorityPredictRequest,
    SeniorityPredictResponse,
    SimilarSearchRequest,
    SimilarSearchResponse,
)

logger = get_logger(__name__)
WEB_DIR = Path(__file__).resolve().parents[1] / "web"


class AppState:
    """In-memory container for loaded warehouse summary, ML models, and retrieval index."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.analytics: dict[str, Any] = {}
        self.registry: dict[str, Any] = {}
        self.salary_bundle: dict[str, Any] | None = None
        self.seniority_bundle: dict[str, Any] | None = None
        self.search_engine: HybridSearchEngine | None = None

    def load(self) -> None:
        s = self.settings
        if s.analytics_summary_path.exists():
            self.analytics = json.loads(s.analytics_summary_path.read_text(encoding="utf-8"))
        if s.registry_path.exists():
            self.registry = json.loads(s.registry_path.read_text(encoding="utf-8"))
        if (s.models_dir / "salary_pipeline.joblib").exists():
            self.salary_bundle = load_salary_bundle(s.models_dir)
        if (s.models_dir / "level_pipeline.joblib").exists():
            self.seniority_bundle = load_seniority_bundle(s.models_dir)
        if (
            (s.models_dir / "retrieval_index.npz").exists()
            and (s.models_dir / "retrieval_vectorizer.joblib").exists()
            and (s.models_dir / "retrieval_tfidf.npz").exists()
            and s.sqlite_db_path.exists()
        ):
            self.search_engine = HybridSearchEngine(s.models_dir, s.sqlite_db_path)
        logger.info(
            "AppState loaded: db=%s, salary=%s, seniority=%s, search=%s",
            s.sqlite_db_path.exists(),
            self.salary_bundle is not None,
            self.seniority_bundle is not None,
            self.search_engine is not None,
        )


def create_app(settings: AppSettings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application."""
    cfg = settings or get_settings()
    state = AppState(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.load()
        yield

    app = FastAPI(
        title="Multi-ATS Job Market Intelligence Platform",
        version="1.0.0",
        description=(
            "End-to-end job market analytics, ML compensation/seniority inference, "
            "and hybrid similarity search over the June 2026 Multi-ATS snapshot (CC BY 4.0)."
        ),
        lifespan=lifespan,
    )
    app.state.intel = state

    app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")
    templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))

    def _base_ctx(request: Request, active_page: str, title: str) -> dict[str, Any]:
        ds_cfg = cfg.config["dataset"]
        return {
            "request": request,
            "active_page": active_page,
            "page_title": title,
            "snapshot_label": ds_cfg["snapshot_label"],
            "license_name": ds_cfg["license"],
            "attribution": ds_cfg["attribution"],
            "revision": ds_cfg["revision"][:12],
        }

    # -------------------- HTML Web Pages --------------------
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def page_overview(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "overview.html", _base_ctx(request, "overview", "Market Overview")
        )

    @app.get("/salaries", response_class=HTMLResponse, include_in_schema=False)
    def page_salaries(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "salaries.html", _base_ctx(request, "salaries", "Salary Analytics")
        )

    @app.get("/skills", response_class=HTMLResponse, include_in_schema=False)
    def page_skills(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "skills.html", _base_ctx(request, "skills", "Skills Intelligence")
        )

    @app.get("/search", response_class=HTMLResponse, include_in_schema=False)
    def page_search(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "search.html", _base_ctx(request, "search", "Job Search & Skill Gap")
        )

    @app.get("/predict", response_class=HTMLResponse, include_in_schema=False)
    def page_predict(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "predict.html", _base_ctx(request, "predict", "ML Inference & Models")
        )

    # -------------------- Versioned REST API (/api/v1) --------------------
    @app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
    def api_health() -> HealthResponse:
        kpis = state.analytics.get("kpis", {})
        return HealthResponse(
            status="ok",
            dataset_revision=cfg.config["dataset"]["revision"],
            snapshot_label=cfg.config["dataset"]["snapshot_label"],
            warehouse_ready=cfg.sqlite_db_path.exists(),
            models_loaded={
                "salary_model": state.salary_bundle is not None,
                "seniority_model": state.seniority_bundle is not None,
                "hybrid_search": state.search_engine is not None,
            },
            total_postings=int(kpis.get("total_postings", 0)),
        )

    @app.get("/api/v1/models", tags=["System"])
    def api_models() -> dict[str, Any]:
        if not state.registry:
            raise HTTPException(status_code=503, detail="Model registry not yet generated.")
        return state.registry

    @app.get("/api/v1/analytics/overview", tags=["Analytics"])
    def api_analytics_overview(
        country: str | None = Query(default=None),
        work_model: str | None = Query(default=None),
    ) -> dict[str, Any]:
        if not state.analytics:
            raise HTTPException(status_code=503, detail="Analytics warehouse not ready.")
        if not country and not work_model:
            return state.analytics

        # Dynamic filtered SQLite slice when user filters overview
        if not cfg.sqlite_db_path.exists():
            raise HTTPException(status_code=503, detail="SQLite warehouse not found.")

        clauses: list[str] = []
        params: list[Any] = []
        if country:
            clauses.append("country_clean = ?")
            params.append(country)
        if work_model:
            clauses.append("work_model_clean = ?")
            params.append(work_model)
        where_sql = f"WHERE {' AND '.join(clauses)}"

        conn = sqlite3.connect(cfg.sqlite_db_path)
        try:
            tot = int(conn.execute(f"SELECT COUNT(*) FROM jobs {where_sql}", params).fetchone()[0])
            comps = int(
                conn.execute(
                    f"SELECT COUNT(DISTINCT company_name) FROM jobs {where_sql}", params
                ).fetchone()[0]
            )
            skills_n = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM jobs {where_sql} AND skills_count > 0", params
                ).fetchone()[0]
            )
            sal_vals = [
                float(r[0])
                for r in conn.execute(
                    f"SELECT annual_usd_clean FROM jobs {where_sql} AND is_clean_usd_salary = 1",
                    params,
                ).fetchall()
            ]
            ats_rows = conn.execute(
                f"SELECT ats_clean, COUNT(*) AS c FROM jobs {where_sql} GROUP BY ats_clean ORDER BY c DESC LIMIT 12",
                params,
            ).fetchall()
            sen_rows = conn.execute(
                f"SELECT COALESCE(job_level_clean, 'Unspecified') AS lvl, COUNT(*) AS c FROM jobs {where_sql} GROUP BY lvl ORDER BY c DESC",
                params,
            ).fetchall()
            country_rows = conn.execute(
                f"SELECT COALESCE(country_clean, 'Unspecified') AS ctry, COUNT(*) AS c FROM jobs {where_sql} GROUP BY ctry ORDER BY c DESC LIMIT 15",
                params,
            ).fetchall()
            wm_rows = conn.execute(
                f"SELECT COALESCE(work_model_clean, 'Unspecified') AS wm, COUNT(*) AS c FROM jobs {where_sql} GROUP BY wm ORDER BY c DESC",
                params,
            ).fetchall()
        finally:
            conn.close()

        med_usd = round(float(np.median(sal_vals)), 0) if sal_vals else None
        q25 = round(float(np.percentile(sal_vals, 25)), 0) if sal_vals else None
        q75 = round(float(np.percentile(sal_vals, 75)), 0) if sal_vals else None

        def _dist(rows: list[tuple[Any, Any]]) -> list[dict[str, Any]]:
            return [
                {
                    "label": str(r[0]),
                    "count": int(r[1]),
                    "pct": round(r[1] / tot * 100, 2) if tot else 0.0,
                }
                for r in rows
            ]

        return {
            "filtered": True,
            "filters": {"country": country, "work_model": work_model},
            "kpis": {
                "total_postings": tot,
                "unique_companies": comps,
                "unique_ats": len(ats_rows),
                "skills_tagged_rows": skills_n,
                "skills_tagged_pct": round(skills_n / tot * 100, 1) if tot else 0.0,
                "clean_usd_rows": len(sal_vals),
                "median_annual_usd": med_usd,
                "q25_annual_usd": q25,
                "q75_annual_usd": q75,
            },
            "ats_distribution": _dist(ats_rows),
            "seniority_distribution": _dist(sen_rows),
            "country_distribution": _dist(country_rows),
            "work_model_distribution": _dist(wm_rows),
            "disclosure_bias": state.analytics.get("disclosure_bias", {}),
        }

    @app.get("/api/v1/analytics/salaries", tags=["Analytics"])
    def api_analytics_salaries(
        pay_basis: str | None = Query(default=None, pattern="^(hourly|yearly)$"),
        job_level: str | None = Query(default=None),
    ) -> dict[str, Any]:
        if not state.analytics:
            raise HTTPException(status_code=503, detail="Analytics warehouse not ready.")
        if not pay_basis and not job_level:
            return state.analytics.get("salary_analytics", {})

        if not cfg.sqlite_db_path.exists():
            raise HTTPException(status_code=503, detail="SQLite warehouse not found.")

        clauses = ["is_clean_usd_salary = 1"]
        params: list[Any] = []
        if pay_basis:
            clauses.append("pay_basis_clean = ?")
            params.append(pay_basis)
        if job_level:
            clauses.append("job_level_clean = ?")
            params.append(job_level)
        where_sql = f"WHERE {' AND '.join(clauses)}"

        conn = sqlite3.connect(cfg.sqlite_db_path)
        try:
            sal_rows = conn.execute(
                f"""
                SELECT annual_usd_clean, us_state,
                       COALESCE(job_level_clean, 'Unspecified') AS lvl,
                       COALESCE(work_model_clean, 'Unspecified') AS wm
                FROM jobs {where_sql}
                """,
                params,
            ).fetchall()
        finally:
            conn.close()

        vals = [float(r[0]) for r in sal_rows]

        hist_edges = [
            15000,
            30000,
            45000,
            60000,
            80000,
            100000,
            130000,
            160000,
            200000,
            300000,
            1000001,
        ]
        hist_labels = [
            "$15k-30k",
            "$30k-45k",
            "$45k-60k",
            "$60k-80k",
            "$80k-100k",
            "$100k-130k",
            "$130k-160k",
            "$160k-200k",
            "$200k-300k",
            "$300k+",
        ]
        counts, _ = np.histogram(np.array(vals, dtype=np.float64), bins=hist_edges)

        def _group_quantiles(key_fn: Any, key_name: str, min_count: int) -> list[dict[str, Any]]:
            grouped: dict[str, list[float]] = {}
            for val_raw, st_raw, lvl_raw, wm_raw in sal_rows:
                key = key_fn(st_raw, lvl_raw, wm_raw)
                if key is not None:
                    grouped.setdefault(str(key), []).append(float(val_raw))
            out: list[dict[str, Any]] = []
            for k, arr in grouped.items():
                if len(arr) >= min_count:
                    q25, med, q75 = np.percentile(arr, [25, 50, 75])
                    out.append(
                        {
                            key_name: k,
                            "count": len(arr),
                            "q25": round(float(q25), 0),
                            "median": round(float(med), 0),
                            "q75": round(float(q75), 0),
                        }
                    )
            out.sort(key=lambda x: x["median"], reverse=True)
            return out

        by_state = _group_quantiles(lambda st, _l, _w: st, "state", min_count=20)
        by_level = _group_quantiles(lambda _s, lvl, _w: lvl, "level", min_count=10)
        by_work_model = _group_quantiles(lambda _s, _l, wm: wm, "work_model", min_count=10)

        return {
            "filtered": True,
            "sample_count": len(vals),
            "histogram": [
                {"bucket": lbl, "total_count": int(cnt)}
                for lbl, cnt in zip(hist_labels, counts, strict=False)
            ],
            "by_level": by_level,
            "by_work_model": by_work_model,
            "by_us_state_top": by_state[:20],
        }

    @app.get("/api/v1/analytics/skills", tags=["Analytics"])
    def api_analytics_skills(
        q: str | None = Query(default=None, max_length=80),
        skill: str | None = Query(default=None, max_length=80),
    ) -> dict[str, Any]:
        if not state.analytics:
            raise HTTPException(status_code=503, detail="Analytics warehouse not ready.")
        skills_data = dict(state.analytics.get("skills_analytics", {}))
        intel = state.analytics.get("skills_intelligence", {})
        coocc = intel.get("cooccurrence", {})

        if q and cfg.sqlite_db_path.exists():
            conn = sqlite3.connect(cfg.sqlite_db_path)
            try:
                rows = conn.execute(
                    """
                    SELECT skill, job_count, clean_usd_count, median_annual_usd, q25_annual_usd, q75_annual_usd, pct_remote, pct_hybrid
                    FROM skill_stats
                    WHERE LOWER(skill) LIKE ?
                    ORDER BY job_count DESC
                    LIMIT 30
                    """,
                    (f"%{q.strip().lower()}%",),
                ).fetchall()
            finally:
                conn.close()
            skills_data["search_matches"] = [
                {
                    "skill": r[0],
                    "job_count": int(r[1]),
                    "clean_usd_count": int(r[2]),
                    "median_annual_usd": r[3],
                    "q25_annual_usd": r[4],
                    "q75_annual_usd": r[5],
                    "pct_remote": r[6],
                    "pct_hybrid": r[7],
                }
                for r in rows
            ]

        coocc_by_lower = {k.lower(): k for k in coocc}
        selected_skill = skill
        if selected_skill and selected_skill not in coocc:
            selected_skill = coocc_by_lower.get(selected_skill.lower(), selected_skill)
        if not selected_skill and skills_data.get("top_demand"):
            selected_skill = skills_data["top_demand"][0]["skill"]
        partners = coocc.get(selected_skill, []) if selected_skill else []

        return {
            **skills_data,
            "clustering": intel.get("clustering", {}),
            "selected_skill": selected_skill,
            "cooccurrence_partners": partners,
            "tracked_cooccurrence_skills": sorted(coocc.keys()),
        }

    @app.get("/api/v1/jobs/search", response_model=JobSearchResponse, tags=["Jobs & Search"])
    def api_jobs_search(
        q: str | None = Query(default=None, max_length=200),
        country: str | None = Query(default=None),
        ats: str | None = Query(default=None),
        work_model: str | None = Query(default=None),
        job_level: str | None = Query(default=None),
        min_usd: float | None = Query(default=None, ge=0),
        max_usd: float | None = Query(default=None, ge=0),
        limit: int = Query(default=20, ge=1, le=50),
        offset: int = Query(default=0, ge=0),
    ) -> JobSearchResponse:
        if not cfg.sqlite_db_path.exists():
            raise HTTPException(status_code=503, detail="SQLite warehouse not ready.")
        total, items = query_jobs(
            cfg.sqlite_db_path,
            q=q,
            country=country,
            ats=ats,
            work_model=work_model,
            job_level=job_level,
            min_usd=min_usd,
            max_usd=max_usd,
            limit=limit,
            offset=offset,
        )
        return JobSearchResponse(total=total, limit=limit, offset=offset, items=items)

    @app.post(
        "/api/v1/search/similar", response_model=SimilarSearchResponse, tags=["Jobs & Search"]
    )
    def api_search_similar(payload: SimilarSearchRequest) -> SimilarSearchResponse:
        if state.search_engine is None:
            raise HTTPException(status_code=503, detail="Hybrid search index not loaded.")
        result = state.search_engine.search_similar(
            query_text=payload.query_text,
            user_skills=payload.user_skills,
            country=payload.country or None,
            work_model=payload.work_model or None,
            job_level=payload.job_level or None,
            top_k=payload.top_k,
        )
        return SimilarSearchResponse(**result)

    @app.post("/api/v1/predict/salary", response_model=SalaryPredictResponse, tags=["ML Inference"])
    def api_predict_salary(payload: SalaryPredictRequest) -> SalaryPredictResponse:
        if state.salary_bundle is None:
            raise HTTPException(status_code=503, detail="Salary model artifact not loaded.")
        pred = predict_salary(
            state.salary_bundle,
            title=payload.title,
            skills=payload.skills,
            description=payload.description,
            work_model=payload.work_model or None,
            job_level=payload.job_level or None,
            employment_type=payload.employment_type or None,
            us_state=payload.us_state or None,
            ats_name=payload.ats_name or None,
        )
        return SalaryPredictResponse(**pred)

    @app.post(
        "/api/v1/predict/level", response_model=SeniorityPredictResponse, tags=["ML Inference"]
    )
    def api_predict_level(payload: SeniorityPredictRequest) -> SeniorityPredictResponse:
        if state.seniority_bundle is None:
            raise HTTPException(status_code=503, detail="Seniority model artifact not loaded.")
        pred = predict_seniority(
            state.seniority_bundle,
            title=payload.title,
            skills=payload.skills,
            description=payload.description,
            work_model=payload.work_model or None,
            employment_type=payload.employment_type or None,
            country=payload.country or None,
            ats_name=payload.ats_name or None,
        )
        return SeniorityPredictResponse(**pred)

    return app


app = create_app()
