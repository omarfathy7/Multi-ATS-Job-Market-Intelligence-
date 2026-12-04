"""Parquet export, SQLite FTS5 warehouse construction, validation, and analytics summaries."""

from __future__ import annotations

import collections
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from job_intel.config import AppSettings, get_logger, get_settings
from job_intel.data.cleaning import clean_postings_dataframe, render_audit_markdown

logger = get_logger(__name__)

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_+#]+")


def validate_cleaned_dataframe(df: pd.DataFrame, cleaning_cfg: dict[str, Any]) -> None:
    """Assert schema, bounds, and integrity invariants on the cleaned DataFrame."""
    quarantined = set(cleaning_cfg["quarantined_columns"])
    leaked_cols = quarantined.intersection(df.columns)
    if leaked_cols:
        raise ValueError(f"Quarantined columns present in cleaned DataFrame: {sorted(leaked_cols)}")

    if "job_id" not in df.columns or not df["job_id"].is_unique:
        raise ValueError("Cleaned DataFrame must have a unique 'job_id' column.")

    valid_wm = {"On-site", "Hybrid", "Remote"}
    observed_wm = set(df["work_model_clean"].dropna().unique())
    if not observed_wm.issubset(valid_wm):
        raise ValueError(f"Unexpected canonical work_model values: {observed_wm - valid_wm}")

    bounds = cleaning_cfg["salary_bounds"]
    clean_sal = df[df["is_clean_usd_salary"]]
    if len(clean_sal) > 0:
        min_allowed = min(
            bounds["annual_min_usd"],
            bounds["hourly_min_usd"] * bounds["hours_per_year"],
        )
        max_allowed = max(
            bounds["annual_max_usd"],
            bounds["hourly_max_usd"] * bounds["hours_per_year"],
        )
        s_vals = clean_sal["annual_usd_clean"]
        if (s_vals < min_allowed).any() or (s_vals > max_allowed).any():
            raise ValueError("Clean annualized USD salary values fell outside configured bounds.")

    if (df["skills_count"] < 0).any():
        raise ValueError("Negative skills_count encountered.")


def _compute_skill_stats_rows(df: pd.DataFrame) -> list[tuple[Any, ...]]:
    """Compute per-skill counts, USD compensation quantiles, and work-model rates."""
    counts: collections.Counter[str] = collections.Counter()
    salaries: dict[str, list[float]] = collections.defaultdict(list)
    remote_hits: collections.Counter[str] = collections.Counter()
    hybrid_hits: collections.Counter[str] = collections.Counter()

    skills_col = df["skills_clean_json"].tolist()
    ann_usd_col = df["annual_usd_clean"].tolist()
    is_clean_col = df["is_clean_usd_salary"].tolist()
    wm_col = df["work_model_clean"].tolist()

    for raw_js, ann, is_clean, wm in zip(
        skills_col, ann_usd_col, is_clean_col, wm_col, strict=False
    ):
        skills = json.loads(raw_js)
        for sk in skills:
            counts[sk] += 1
            if is_clean and ann is not None and not np.isnan(ann):
                salaries[sk].append(float(ann))
            if wm == "Remote":
                remote_hits[sk] += 1
            elif wm == "Hybrid":
                hybrid_hits[sk] += 1

    rows: list[tuple[Any, ...]] = []
    for skill, cnt in counts.most_common():
        s_list = salaries.get(skill, [])
        if len(s_list) >= 10:
            arr = np.array(s_list, dtype=np.float64)
            q25, med, q75 = np.percentile(arr, [25, 50, 75])
            q25_v, med_v, q75_v = round(float(q25), 2), round(float(med), 2), round(float(q75), 2)
        else:
            q25_v, med_v, q75_v = None, None, None
        rows.append(
            (
                skill,
                int(cnt),
                int(len(s_list)),
                med_v,
                q25_v,
                q75_v,
                round(remote_hits[skill] / cnt * 100, 2),
                round(hybrid_hits[skill] / cnt * 100, 2),
            )
        )
    return rows


def build_sqlite_warehouse(df: pd.DataFrame, db_path: Path) -> None:
    """Write normalized jobs table, FTS5 full-text index, and skill_stats to SQLite."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(".db.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(tmp_path)
    try:
        conn.execute("PRAGMA journal_mode=OFF;")
        conn.execute("PRAGMA synchronous=OFF;")
        conn.execute("PRAGMA temp_store=MEMORY;")

        conn.execute(
            """
            CREATE TABLE jobs (
                job_id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                normalized_title TEXT,
                company_name TEXT NOT NULL,
                ats_clean TEXT NOT NULL,
                employment_type_clean TEXT,
                work_model_clean TEXT,
                job_level_clean TEXT,
                job_level_normalized TEXT,
                country_clean TEXT,
                us_state TEXT,
                city TEXT,
                location_resolved TEXT,
                skills_clean_json TEXT NOT NULL,
                skills_count INTEGER NOT NULL,
                min_qual_text TEXT,
                responsibilities_text TEXT,
                benefits_text TEXT,
                job_description TEXT NOT NULL,
                salary_min REAL,
                salary_max REAL,
                salary_currency_clean TEXT,
                salary_unit_clean TEXT,
                pay_basis_clean TEXT,
                annual_usd_clean REAL,
                is_clean_usd_salary INTEGER NOT NULL
            );
            """
        )

        sqlite_cols = [
            "job_id",
            "title",
            "normalized_title",
            "company_name",
            "ats_clean",
            "employment_type_clean",
            "work_model_clean",
            "job_level_clean",
            "job_level_normalized",
            "country_clean",
            "us_state",
            "city",
            "location_resolved",
            "skills_clean_json",
            "skills_count",
            "min_qual_text",
            "responsibilities_text",
            "benefits_text",
            "job_description",
            "salary_min",
            "salary_max",
            "salary_currency_clean",
            "salary_unit_clean",
            "pay_basis_clean",
            "annual_usd_clean",
            "is_clean_usd_salary",
        ]

        insert_df = df[sqlite_cols].copy()
        insert_df["is_clean_usd_salary"] = insert_df["is_clean_usd_salary"].astype(int)
        # Convert pandas NaN to None cleanly for SQLite NULL storage
        records = [
            tuple(None if pd.isna(val) else val for val in row)
            for row in insert_df.itertuples(index=False, name=None)
        ]

        placeholders = ", ".join(["?"] * len(sqlite_cols))
        conn.executemany(
            f"INSERT INTO jobs ({', '.join(sqlite_cols)}) VALUES ({placeholders});",
            records,
        )

        for idx_col in [
            "country_clean",
            "us_state",
            "ats_clean",
            "work_model_clean",
            "job_level_clean",
            "is_clean_usd_salary",
            "annual_usd_clean",
        ]:
            conn.execute(f"CREATE INDEX idx_jobs_{idx_col} ON jobs({idx_col});")

        # FTS5 full-text search table aligned on rowid = job_id
        conn.execute(
            """
            CREATE VIRTUAL TABLE jobs_fts USING fts5(
                title,
                company_name,
                skills_text,
                job_description
            );
            """
        )
        fts_rows = [
            (
                int(jid),
                title or "",
                comp or "",
                " ".join(json.loads(sk_js)),
                jd or "",
            )
            for jid, title, comp, sk_js, jd in zip(
                df["job_id"],
                df["title"],
                df["company_name"],
                df["skills_clean_json"],
                df["job_description"],
                strict=False,
            )
        ]
        conn.executemany(
            "INSERT INTO jobs_fts(rowid, title, company_name, skills_text, job_description) VALUES (?, ?, ?, ?, ?);",
            fts_rows,
        )

        # Pre-aggregated skill statistics table
        conn.execute(
            """
            CREATE TABLE skill_stats (
                skill TEXT PRIMARY KEY,
                job_count INTEGER NOT NULL,
                clean_usd_count INTEGER NOT NULL,
                median_annual_usd REAL,
                q25_annual_usd REAL,
                q75_annual_usd REAL,
                pct_remote REAL NOT NULL,
                pct_hybrid REAL NOT NULL
            );
            """
        )
        skill_rows = _compute_skill_stats_rows(df)
        conn.executemany(
            "INSERT INTO skill_stats VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
            skill_rows,
        )
        conn.execute("CREATE INDEX idx_skill_stats_count ON skill_stats(job_count DESC);")
        conn.commit()
    finally:
        conn.close()

    tmp_path.replace(db_path)
    logger.info("Built SQLite FTS5 warehouse at %s", db_path)


def compute_analytics_summary(
    df: pd.DataFrame, audit_metrics: dict[str, Any], db_path: Path
) -> dict[str, Any]:
    """Compute structured market, salary, and skills summary tables from cleaned data."""
    total_rows = len(df)
    clean_sal = df[df["is_clean_usd_salary"]].copy()

    def _dist_records(
        series: pd.Series, top_n: int = 15, fill_label: str = "Unspecified"
    ) -> list[dict[str, Any]]:
        vc = series.fillna(fill_label).value_counts().head(top_n)
        return [
            {"label": str(k), "count": int(v), "pct": round(float(v / total_rows * 100), 2)}
            for k, v in vc.items()
        ]

    # Salary quantiles by seniority tier
    sal_by_level = []
    for lvl, grp in clean_sal.groupby(clean_sal["job_level_clean"].fillna("Unspecified")):
        if len(grp) < 20:
            continue
        q25, med, q75 = np.percentile(grp["annual_usd_clean"], [25, 50, 75])
        sal_by_level.append(
            {
                "level": str(lvl),
                "count": int(len(grp)),
                "q25": round(float(q25), 0),
                "median": round(float(med), 0),
                "q75": round(float(q75), 0),
                "hourly_share_pct": round(
                    float((grp["pay_basis_clean"] == "hourly").mean() * 100), 1
                ),
            }
        )
    sal_by_level.sort(key=lambda x: x["median"], reverse=True)

    # Salary quantiles by work model
    sal_by_wm = []
    for wm, grp in clean_sal.groupby(clean_sal["work_model_clean"].fillna("Unspecified")):
        if len(grp) < 20:
            continue
        q25, med, q75 = np.percentile(grp["annual_usd_clean"], [25, 50, 75])
        sal_by_wm.append(
            {
                "work_model": str(wm),
                "count": int(len(grp)),
                "q25": round(float(q25), 0),
                "median": round(float(med), 0),
                "q75": round(float(q75), 0),
            }
        )
    sal_by_wm.sort(key=lambda x: x["median"], reverse=True)

    # Top US states by median USD compensation (min n=50)
    us_sal = clean_sal[clean_sal["us_state"].notna()]
    sal_by_state = []
    for st, grp in us_sal.groupby("us_state"):
        if len(grp) < 50:
            continue
        q25, med, q75 = np.percentile(grp["annual_usd_clean"], [25, 50, 75])
        sal_by_state.append(
            {
                "state": str(st),
                "count": int(len(grp)),
                "q25": round(float(q25), 0),
                "median": round(float(med), 0),
                "q75": round(float(q75), 0),
            }
        )
    sal_by_state.sort(key=lambda x: x["median"], reverse=True)

    # Annualized salary histogram bins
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
    hourly_vals = clean_sal.loc[
        clean_sal["pay_basis_clean"] == "hourly", "annual_usd_clean"
    ].to_numpy()
    yearly_vals = clean_sal.loc[
        clean_sal["pay_basis_clean"] == "yearly", "annual_usd_clean"
    ].to_numpy()
    h_counts, _ = np.histogram(hourly_vals, bins=hist_edges)
    y_counts, _ = np.histogram(yearly_vals, bins=hist_edges)
    salary_histogram = [
        {
            "bucket": lbl,
            "hourly_count": int(hc),
            "yearly_count": int(yc),
            "total_count": int(hc + yc),
        }
        for lbl, hc, yc in zip(hist_labels, h_counts, y_counts, strict=False)
    ]

    # Top skills pulled from SQLite skill_stats
    conn = sqlite3.connect(db_path)
    try:
        top_skills_rows = conn.execute(
            """
            SELECT skill, job_count, clean_usd_count, median_annual_usd, q25_annual_usd, q75_annual_usd, pct_remote, pct_hybrid
            FROM skill_stats
            ORDER BY job_count DESC
            LIMIT 40
            """
        ).fetchall()
        highest_paying_skills_rows = conn.execute(
            """
            SELECT skill, job_count, clean_usd_count, median_annual_usd, q25_annual_usd, q75_annual_usd, pct_remote, pct_hybrid
            FROM skill_stats
            WHERE clean_usd_count >= 100 AND median_annual_usd IS NOT NULL
            ORDER BY median_annual_usd DESC
            LIMIT 25
            """
        ).fetchall()
    finally:
        conn.close()

    def _fmt_skill_rows(rows: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
        return [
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

    sal_quantiles = audit_metrics["salary_audit"]["annual_usd_quantiles"]
    ats_bias = audit_metrics["salary_audit"]["disclosure_bias_by_ats"]
    country_bias = audit_metrics["salary_audit"]["disclosure_bias_by_country"]

    return {
        "kpis": {
            "total_postings": int(total_rows),
            "unique_companies": audit_metrics["unique_companies"],
            "unique_ats": audit_metrics["unique_ats_platforms"],
            "clean_countries": audit_metrics["clean_unique_countries"],
            "skills_tagged_rows": audit_metrics["skills_audit"]["rows_with_skills"],
            "skills_tagged_pct": round(
                audit_metrics["skills_audit"]["rows_with_skills"] / total_rows * 100, 1
            ),
            "clean_usd_rows": audit_metrics["salary_audit"]["clean_usd_total_rows"],
            "median_annual_usd": sal_quantiles.get("0.5"),
            "q25_annual_usd": sal_quantiles.get("0.25"),
            "q75_annual_usd": sal_quantiles.get("0.75"),
        },
        "ats_distribution": _dist_records(df["ats_clean"], top_n=15),
        "country_distribution": _dist_records(df["country_clean"], top_n=15),
        "work_model_distribution": _dist_records(df["work_model_clean"], top_n=10),
        "employment_type_distribution": _dist_records(df["employment_type_clean"], top_n=10),
        "seniority_distribution": _dist_records(df["job_level_clean"], top_n=10),
        "disclosure_bias": {
            "by_country": [{"country": k, **v} for k, v in country_bias.items()],
            "by_ats": [{"ats": k, **v} for k, v in ats_bias.items()],
        },
        "salary_analytics": {
            "histogram": salary_histogram,
            "by_level": sal_by_level,
            "by_work_model": sal_by_wm,
            "by_us_state_top": sal_by_state[:20],
        },
        "skills_analytics": {
            "top_demand": _fmt_skill_rows(top_skills_rows),
            "highest_paying": _fmt_skill_rows(highest_paying_skills_rows),
            "canonical_unique_skills": audit_metrics["skills_audit"]["canonical_unique_skills"],
        },
    }


def sanitize_fts5_query(query_text: str) -> str:
    """Convert raw user query text into safe double-quoted FTS5 OR/AND terms."""
    tokens = _FTS_TOKEN_RE.findall(query_text)
    if not tokens:
        return ""
    return " ".join(f'"{tok}"' for tok in tokens[:12])


def query_jobs(
    db_path: Path,
    *,
    q: str | None = None,
    country: str | None = None,
    ats: str | None = None,
    work_model: str | None = None,
    job_level: str | None = None,
    min_usd: float | None = None,
    max_usd: float | None = None,
    limit: int = 25,
    offset: int = 0,
) -> tuple[int, list[dict[str, Any]]]:
    """Run parameterized SQLite (+ FTS5) search across the job postings warehouse."""
    where_clauses: list[str] = []
    params: list[Any] = []

    fts_query = sanitize_fts5_query(q) if q else ""
    base_from = "FROM jobs j"
    order_by = "ORDER BY j.job_id ASC"
    if fts_query:
        base_from = "FROM jobs j JOIN jobs_fts f ON f.rowid = j.job_id"
        where_clauses.append("jobs_fts MATCH ?")
        params.append(fts_query)
        order_by = "ORDER BY bm25(jobs_fts), j.job_id ASC"

    if country:
        where_clauses.append("j.country_clean = ?")
        params.append(country)
    if ats:
        where_clauses.append("j.ats_clean = ?")
        params.append(ats)
    if work_model:
        where_clauses.append("j.work_model_clean = ?")
        params.append(work_model)
    if job_level:
        where_clauses.append("j.job_level_clean = ?")
        params.append(job_level)
    if min_usd is not None:
        where_clauses.append("j.is_clean_usd_salary = 1 AND j.annual_usd_clean >= ?")
        params.append(min_usd)
    if max_usd is not None:
        where_clauses.append("j.is_clean_usd_salary = 1 AND j.annual_usd_clean <= ?")
        params.append(max_usd)

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        total = int(conn.execute(f"SELECT COUNT(*) {base_from} {where_sql}", params).fetchone()[0])
        rows = conn.execute(
            f"""
            SELECT
                j.job_id, j.title, j.company_name, j.ats_clean, j.work_model_clean,
                j.job_level_clean, j.employment_type_clean, j.country_clean, j.us_state,
                j.location_resolved, j.skills_clean_json, j.annual_usd_clean,
                j.pay_basis_clean, j.salary_currency_clean, j.salary_min, j.salary_max,
                j.job_description
            {base_from}
            {where_sql}
            {order_by}
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()
    finally:
        conn.close()

    items = []
    for r in rows:
        item = dict(r)
        item["skills"] = json.loads(item.pop("skills_clean_json") or "[]")
        items.append(item)
    return total, items


def run_warehouse_pipeline(settings: AppSettings | None = None) -> dict[str, Any]:
    """Execute cleaning, validation, Parquet write, SQLite FTS5 build, and audit generation."""
    cfg = settings or get_settings()
    if not cfg.raw_parquet_path.exists():
        raise FileNotFoundError(
            f"Raw dataset missing at {cfg.raw_parquet_path}. Run scripts/acquire_data.py first."
        )

    cfg.interim_dir.mkdir(parents=True, exist_ok=True)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    cfg.docs_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading raw parquet from %s", cfg.raw_parquet_path)
    raw_df = pd.read_parquet(cfg.raw_parquet_path)

    cleaned_df, audit_metrics = clean_postings_dataframe(raw_df, cfg.config["cleaning"])
    validate_cleaned_dataframe(cleaned_df, cfg.config["cleaning"])

    # Write cleaned Parquet atomically
    tmp_parquet = cfg.clean_parquet_path.with_suffix(".parquet.tmp")
    cleaned_df.to_parquet(tmp_parquet, index=False, compression="snappy")
    tmp_parquet.replace(cfg.clean_parquet_path)
    logger.info("Wrote cleaned Parquet to %s", cfg.clean_parquet_path)

    # Build SQLite FTS5 warehouse
    build_sqlite_warehouse(cleaned_df, cfg.sqlite_db_path)

    # Write programmatic audit JSON + Markdown report
    source_meta = (
        json.loads(cfg.source_metadata_path.read_text(encoding="utf-8"))
        if cfg.source_metadata_path.exists()
        else {}
    )
    audit_json_path = cfg.interim_dir / "data_audit.json"
    audit_json_path.write_text(json.dumps(audit_metrics, indent=2), encoding="utf-8")

    audit_md_path = cfg.docs_dir / "data_audit_report.md"
    audit_md_path.write_text(render_audit_markdown(audit_metrics, source_meta), encoding="utf-8")

    # Write precomputed analytics JSON summary
    analytics = compute_analytics_summary(cleaned_df, audit_metrics, cfg.sqlite_db_path)
    cfg.analytics_summary_path.write_text(json.dumps(analytics, indent=2), encoding="utf-8")
    logger.info("Generated analytics summary at %s", cfg.analytics_summary_path)

    return {
        "rows_processed": len(cleaned_df),
        "clean_parquet": str(cfg.clean_parquet_path),
        "sqlite_db": str(cfg.sqlite_db_path),
        "audit_report": str(audit_md_path),
        "analytics_summary": str(cfg.analytics_summary_path),
    }
