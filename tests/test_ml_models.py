"""Unit and pipeline tests for grouped salary regression and seniority classification."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from job_intel.data.cleaning import clean_postings_dataframe
from job_intel.ml.salary import load_salary_bundle, predict_salary, train_and_evaluate_salary_model
from job_intel.ml.seniority import (
    load_seniority_bundle,
    predict_seniority,
    train_and_evaluate_seniority_model,
)


def _make_synthetic_raw_corpus(n_companies: int = 12, rows_per_co: int = 10) -> pd.DataFrame:
    levels = ["Intern", "Entry", "Mid", "Senior", "Director"]
    rows = []
    for c_idx in range(n_companies):
        comp = f"Company_{c_idx}"
        for r_idx in range(rows_per_co):
            lvl = levels[(c_idx + r_idx) % len(levels)]
            is_hourly = lvl in {"Intern", "Entry"}
            base_sal = {
                "Intern": 20.0,
                "Entry": 24.0,
                "Mid": 90000.0,
                "Senior": 145000.0,
                "Director": 210000.0,
            }[lvl]
            skills = (
                ["Python", "SQL", "Statistics"]
                if lvl in {"Mid", "Senior", "Director"}
                else ["Customer Service", "Communication", "Excel"]
            )
            rows.append(
                {
                    "title": f"{lvl} Specialist Role {r_idx}",
                    "normalized_title": f"{lvl} Specialist",
                    "company_name": comp,
                    "ats_name": "Workday" if c_idx % 2 == 0 else "Greenhouse",
                    "employment_type": "Full-time",
                    "work_model": "Remote" if r_idx % 2 == 0 else "On-site",
                    "experience_level": lvl,
                    "job_level_normalized": lvl,
                    "skills_required": json.dumps(skills),
                    "minimum_qualifications": json.dumps([f"{lvl} qualification required"]),
                    "preferred_qualifications": None,
                    "responsibilities": json.dumps(["Deliver analytical outcomes"]),
                    "certifications": None,
                    "languages_required": None,
                    "salary_min": base_sal * 0.95,
                    "salary_max": base_sal * 1.05,
                    "salary_currency": "USD",
                    "salary_rate_unit": "hour" if is_hourly else "year",
                    "salary_type": None,
                    "pay_frequency": None,
                    "bonus": None,
                    "equity": None,
                    "on_target_earnings": None,
                    "benefits": None,
                    "city": "Austin",
                    "country": "USA",
                    "location_resolved": "Austin,TX,United States",
                    "locations": None,
                    "remote_eligibility_regions": None,
                    "latitude": 30.2,
                    "longitude": -97.7,
                    "visa_sponsorship_available": None,
                    "work_authorization_requirements": None,
                    "security_clearance": None,
                    "relocation_assistance": "False",
                    "travel_required": "False",
                    "travel_percentage": 0.0,
                    "date_posted": None,
                    "closing_date": None,
                    "job_description": f"Execute {lvl} responsibilities using {' '.join(skills)}.",
                    "industry": None,
                    "function": None,
                    "occupational_category": None,
                    "schedule": None,
                    "shift": None,
                    "years_experience_numeric": None,
                    "education_level": None,
                }
            )
    return pd.DataFrame(rows)


def test_salary_and_seniority_pipelines_roundtrip(temp_settings) -> None:
    raw_df = _make_synthetic_raw_corpus(n_companies=15, rows_per_co=8)
    clean_df, _ = clean_postings_dataframe(raw_df, temp_settings.config["cleaning"])

    sal_report = train_and_evaluate_salary_model(clean_df, settings=temp_settings)
    assert sal_report["train_rows"] > 0 and sal_report["test_rows"] > 0
    assert (temp_settings.models_dir / "salary_pipeline.joblib").exists()

    sal_bundle = load_salary_bundle(temp_settings.models_dir)
    sal_pred = predict_salary(
        sal_bundle,
        title="Senior Data Analyst",
        skills=["Python", "SQL"],
        description="Build data pipelines",
        work_model="Remote",
        job_level="Senior",
        us_state="TX",
    )
    assert 15000.0 <= sal_pred["predicted_annual_usd"] <= 1000000.0
    assert sal_pred["interval_80_low_usd"] <= sal_pred["predicted_annual_usd"]
    assert sal_pred["interval_80_high_usd"] >= sal_pred["predicted_annual_usd"]

    sen_report = train_and_evaluate_seniority_model(clean_df, settings=temp_settings)
    assert sen_report["held_out_test_metrics"]["macro_f1"] >= 0.0
    assert (temp_settings.models_dir / "level_pipeline.joblib").exists()

    sen_bundle = load_seniority_bundle(temp_settings.models_dir)
    sen_pred = predict_seniority(
        sen_bundle,
        title="Senior Analyst",
        skills=["Python", "SQL"],
        description="Lead quantitative projects",
    )
    assert sen_pred["predicted_level"] in sen_report["classes"]
    assert np.isclose(sum(sen_pred["probabilities"].values()), 1.0, atol=1e-2)
