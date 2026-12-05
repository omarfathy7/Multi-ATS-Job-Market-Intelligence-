"""Leakage-safe feature extraction helpers shared across training, notebooks, and serving."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from job_intel.data.cleaning import mask_seniority_keywords, normalize_text, scrub_salary_leakage

_SKILLS_SPLIT_RE = re.compile(r"[,\n;]+")


def _extract_col(df: pd.DataFrame, col: str) -> pd.Series:
    if isinstance(df, pd.DataFrame) and col in df.columns:
        return df[col].fillna("").astype(str)
    raise KeyError(f"Expected column '{col}' in DataFrame input.")


def extract_title_text(df: pd.DataFrame) -> pd.Series:
    """Return scrubbed title text series for TfidfVectorizer."""
    return _extract_col(df, "title_input")


def extract_skills_text(df: pd.DataFrame) -> pd.Series:
    """Return space/comma-joined canonical skill phrases for TfidfVectorizer."""
    return _extract_col(df, "skills_input")


def extract_body_text(df: pd.DataFrame) -> pd.Series:
    """Return scrubbed body text (description + qualifications) for TfidfVectorizer."""
    return _extract_col(df, "body_input")


def format_skills_text(skills_value: Any) -> str:
    """Convert JSON-encoded list, Python list, or delimited string into normalized phrase text."""
    if isinstance(skills_value, list):
        items = [normalize_text(x) for x in skills_value if normalize_text(x)]
        return " , ".join(items)
    raw = normalize_text(skills_value)
    if not raw:
        return ""
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return " , ".join(normalize_text(x) for x in parsed if normalize_text(x))
        except json.JSONDecodeError:
            pass
    parts = [p.strip() for p in _SKILLS_SPLIT_RE.split(raw) if p.strip()]
    return " , ".join(parts)


def prepare_inference_frame(
    *,
    title: str,
    skills: list[str] | str = "",
    description: str = "",
    min_qual: str = "",
    responsibilities: str = "",
    work_model: str | None = None,
    job_level: str | None = None,
    employment_type: str | None = None,
    us_state: str | None = None,
    country: str | None = None,
    ats_name: str | None = None,
    pay_basis: str | None = None,
    mask_seniority: bool = False,
) -> pd.DataFrame:
    """Construct a single-row DataFrame matching training feature columns."""
    clean_title = scrub_salary_leakage(title)
    clean_body = scrub_salary_leakage(f"{description} {min_qual} {responsibilities}".strip())
    skills_str = format_skills_text(skills)
    skills_count = len([s for s in skills_str.split(" , ") if s.strip()]) if skills_str else 0

    if mask_seniority:
        clean_title = mask_seniority_keywords(clean_title)
        clean_body = mask_seniority_keywords(clean_body)

    clean_state = normalize_text(us_state).upper() if us_state else ""
    return pd.DataFrame(
        [
            {
                "title_input": clean_title,
                "skills_input": skills_str,
                "body_input": clean_body,
                "skills_count": float(skills_count),
                "desc_word_count": float(len(clean_body.split())),
                "work_model_clean": (work_model or "").strip() or "Missing",
                "job_level_clean": (job_level or "").strip() or "Missing",
                "employment_type_clean": (employment_type or "").strip() or "Missing",
                "us_state": clean_state or "Missing",
                "country_clean": (country or "").strip() or "Missing",
                "ats_clean": (ats_name or "").strip() or "Unknown",
                "pay_basis_clean": (pay_basis or "").strip() or "Unknown",
            }
        ]
    )


def build_feature_dataframe(df: pd.DataFrame, *, mask_seniority: bool = False) -> pd.DataFrame:
    """Create standardized leak-scrubbed feature DataFrame from cleaned warehouse DataFrame."""
    titles = df["title"].fillna("").map(scrub_salary_leakage)
    body = (
        df["job_description_scrubbed"].fillna("")
        + " "
        + df["min_qual_scrubbed"].fillna("")
        + " "
        + df["responsibilities_text"].fillna("").map(scrub_salary_leakage)
    ).str.strip()

    if mask_seniority:
        titles = titles.map(mask_seniority_keywords)
        body = body.map(mask_seniority_keywords)

    skills_input = df["skills_clean_json"].map(format_skills_text)
    desc_words = body.str.split().str.len().astype(float)

    return pd.DataFrame(
        {
            "title_input": titles,
            "skills_input": skills_input,
            "body_input": body,
            "skills_count": df["skills_count"].astype(float),
            "desc_word_count": desc_words,
            "work_model_clean": df["work_model_clean"].fillna("Missing").astype(str),
            "job_level_clean": df["job_level_clean"].fillna("Missing").astype(str),
            "employment_type_clean": df["employment_type_clean"].fillna("Missing").astype(str),
            "us_state": df["us_state"].fillna("Missing").astype(str),
            "country_clean": df["country_clean"].fillna("Missing").astype(str),
            "ats_clean": df["ats_clean"].fillna("Unknown").astype(str),
            "pay_basis_clean": df["pay_basis_clean"].fillna("Unknown").astype(str),
        },
        index=df.index,
    )


def build_sparse_preprocessor(
    *,
    categorical_cols: list[str],
    numeric_cols: list[str],
    title_max_features: int = 2500,
    skills_max_features: int = 2000,
    body_max_features: int = 3500,
    min_df: int = 3,
) -> ColumnTransformer:
    """Build a unified sparse TF-IDF + categorical OHE + numeric ColumnTransformer."""
    title_pipe = Pipeline(
        [
            ("select", FunctionTransformer(extract_title_text, validate=False)),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=min_df,
                    max_features=title_max_features,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    skills_pipe = Pipeline(
        [
            ("select", FunctionTransformer(extract_skills_text, validate=False)),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=min_df,
                    max_features=skills_max_features,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    body_pipe = Pipeline(
        [
            ("select", FunctionTransformer(extract_body_text, validate=False)),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=min_df,
                    max_features=body_max_features,
                    stop_words="english",
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
        ]
    )
    num_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler(with_mean=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("title_tfidf", title_pipe, ["title_input"]),
            ("skills_tfidf", skills_pipe, ["skills_input"]),
            ("body_tfidf", body_pipe, ["body_input"]),
            ("cat", cat_pipe, categorical_cols),
            ("num", num_pipe, numeric_cols),
        ],
        sparse_threshold=1.0,
    )


def build_numeric_target_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics on dollar scale and log scale."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), a_min=1.0, a_max=None)
    abs_err = np.abs(y_true - y_pred)
    log_true = np.log1p(y_true)
    log_pred = np.log1p(y_pred)
    rmsle = float(np.sqrt(np.mean((log_true - log_pred) ** 2)))
    mae = float(np.mean(abs_err))
    mdae = float(np.median(abs_err))
    ss_res_log = float(np.sum((log_true - log_pred) ** 2))
    ss_tot_log = float(np.sum((log_true - np.mean(log_true)) ** 2))
    r2_log = float(1.0 - ss_res_log / ss_tot_log) if ss_tot_log > 0 else 0.0
    within_20 = float(np.mean(abs_err / np.maximum(y_true, 1.0) <= 0.20) * 100.0)
    return {
        "rmsle": round(rmsle, 4),
        "r2_log": round(r2_log, 4),
        "mae_usd": round(mae, 2),
        "mdae_usd": round(mdae, 2),
        "within_20pct": round(within_20, 2),
    }
