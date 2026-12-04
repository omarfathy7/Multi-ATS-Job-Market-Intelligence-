"""Typed Pydantic v2 schemas defining FastAPI /api/v1 request and response contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    dataset_revision: str
    snapshot_label: str
    warehouse_ready: bool
    models_loaded: dict[str, bool]
    total_postings: int


class JobSearchItem(BaseModel):
    job_id: int
    title: str
    company_name: str
    ats_clean: str
    work_model_clean: str | None = None
    job_level_clean: str | None = None
    employment_type_clean: str | None = None
    country_clean: str | None = None
    us_state: str | None = None
    location_resolved: str | None = None
    skills: list[str] = Field(default_factory=list)
    annual_usd_clean: float | None = None
    pay_basis_clean: str | None = None
    salary_currency_clean: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    job_description: str
    similarity_score: float | None = None


class JobSearchResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[JobSearchItem]


class SimilarSearchRequest(BaseModel):
    query_text: str = Field(..., min_length=2, max_length=1000)
    user_skills: list[str] = Field(default_factory=list, max_length=30)
    country: str | None = None
    work_model: str | None = None
    job_level: str | None = None
    top_k: int = Field(default=10, ge=1, le=25)


class SkillGapItem(BaseModel):
    skill: str
    frequency_in_matches: int
    match_share_pct: float


class SimilarSearchResponse(BaseModel):
    results: list[JobSearchItem]
    skill_gap: list[SkillGapItem]
    matched_salary_summary: dict[str, Any] | None = None
    user_skills_canonical: list[str]


class SalaryPredictRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=200)
    skills: list[str] = Field(default_factory=list, max_length=30)
    description: str = Field(default="", max_length=3000)
    work_model: str | None = None
    job_level: str | None = None
    employment_type: str | None = None
    us_state: str | None = None
    ats_name: str | None = None


class SalaryPredictResponse(BaseModel):
    predicted_annual_usd: float
    interval_80_low_usd: float
    interval_80_high_usd: float
    predicted_hourly_equiv_usd: float
    model_name: str
    scope_note: str = "Trained on disclosed clean US/USD postings only; reflects compensation patterns in June 2026 Multi-ATS snapshot."


class SeniorityPredictRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=200)
    skills: list[str] = Field(default_factory=list, max_length=30)
    description: str = Field(default="", max_length=3000)
    work_model: str | None = None
    employment_type: str | None = None
    country: str | None = None
    ats_name: str | None = None


class SeniorityPredictResponse(BaseModel):
    predicted_level: str
    probabilities: dict[str, float]
    model_name: str
