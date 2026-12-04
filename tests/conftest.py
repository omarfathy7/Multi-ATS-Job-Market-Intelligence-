"""Shared synthetic fixtures for fast offline unit, pipeline, and API tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from job_intel.config import AppSettings, get_settings


@pytest.fixture()
def cleaning_cfg() -> dict:
    return get_settings().config["cleaning"]


@pytest.fixture()
def sample_raw_df() -> pd.DataFrame:
    """Create a realistic synthetic raw DataFrame mirroring Multi-ATS edge cases."""
    rows = [
        {
            "title": "Senior Data Scientist ($140,000 - $170,000)",
            "normalized_title": "Data Scientist",
            "company_name": "Acme Analytics",
            "ats_name": "Greenhouse",
            "industry": "Tech",
            "function": "Data",
            "occupational_category": "Tech",
            "employment_type": "Full-Time",
            "work_model": "Remote",
            "schedule": None,
            "shift": None,
            "experience_level": "Senior",
            "job_level_normalized": "Senior",
            "years_experience_numeric": 5.0,
            "education_level": "MS",
            "skills_required": json.dumps(["python", "SQL", "Machine learning", "python"]),
            "minimum_qualifications": json.dumps(["5+ years Python and SQL"]),
            "preferred_qualifications": json.dumps(["PhD preferred"]),
            "responsibilities": json.dumps(["Build ML pipelines"]),
            "certifications": None,
            "languages_required": json.dumps(["English"]),
            "salary_min": 140000.0,
            "salary_max": 170000.0,
            "salary_currency": "USD",
            "salary_rate_unit": "Annual",
            "salary_type": "Program Management",  # shifted/corrupted column
            "pay_frequency": '["401k"]',  # shifted/corrupted column
            "bonus": "Medical Dental",  # shifted
            "equity": '["laptop"]',  # shifted
            "on_target_earnings": "Bonus",
            "benefits": json.dumps(["401k", "Health Insurance"]),
            "city": "Austin",
            "country": "USA",
            "location_resolved": "Austin,Texas,United States",
            "locations": json.dumps(["Austin,Texas,United States"]),
            "remote_eligibility_regions": "US",
            "latitude": 30.26,
            "longitude": -97.74,
            "visa_sponsorship_available": None,
            "work_authorization_requirements": "10% travel",  # shifted
            "security_clearance": '["Follow safety PPE"]',  # shifted
            "relocation_assistance": "False",
            "travel_required": "False",
            "travel_percentage": 0.0,
            "date_posted": "06/01/2026",
            "closing_date": None,
            "job_description": "Lead ML pricing models at $150k/year using Python and SQL.",
        },
        {
            "title": "Barista Part Time",
            "normalized_title": "Barista",
            "company_name": "Bean Co",
            "ats_name": "Workday",
            "industry": None,
            "function": None,
            "occupational_category": None,
            "employment_type": "Part Time",
            "work_model": "On\u2011site",
            "schedule": None,
            "shift": None,
            "experience_level": "Entry",
            "job_level_normalized": "Entry",
            "years_experience_numeric": None,
            "education_level": None,
            "skills_required": json.dumps(["customer service", "Cash Handling", "POS"]),
            "minimum_qualifications": json.dumps(["Friendly attitude"]),
            "preferred_qualifications": None,
            "responsibilities": json.dumps(["Serve coffee and operate POS"]),
            "certifications": None,
            "languages_required": None,
            "salary_min": 18.0,
            "salary_max": 22.0,
            "salary_currency": "USD",
            "salary_rate_unit": "hour",
            "salary_type": None,
            "pay_frequency": None,
            "bonus": None,
            "equity": None,
            "on_target_earnings": None,
            "benefits": None,
            "city": "Chicago",
            "country": "United States of America",
            "location_resolved": "Chicago,IL,United States",
            "locations": json.dumps(["Chicago,IL,United States"]),
            "remote_eligibility_regions": None,
            "latitude": 41.87,
            "longitude": -87.62,
            "visa_sponsorship_available": None,
            "work_authorization_requirements": None,
            "security_clearance": None,
            "relocation_assistance": "False",
            "travel_required": "False",
            "travel_percentage": 0.0,
            "date_posted": None,
            "closing_date": None,
            "job_description": "Serve espresso beverages and handle customer transactions at $20 per hour.",
        },
        {
            "title": "Corrupted Salary Example",
            "normalized_title": "Analyst",
            "company_name": "Edge Case Ltd",
            "ats_name": "iCIMS",
            "industry": None,
            "function": None,
            "occupational_category": None,
            "employment_type": "Full-time",
            "work_model": "??",
            "schedule": None,
            "shift": None,
            "experience_level": "Mid",
            "job_level_normalized": "Mid",
            "years_experience_numeric": None,
            "education_level": None,
            "skills_required": "{not-valid-json",
            "minimum_qualifications": None,
            "preferred_qualifications": None,
            "responsibilities": json.dumps(["Analyze data"]),
            "certifications": None,
            "languages_required": None,
            "salary_min": 32.0,  # Hourly rate mislabeled as yearly -> must fail bounds
            "salary_max": 40.0,
            "salary_currency": "USD",
            "salary_rate_unit": "year",
            "salary_type": None,
            "pay_frequency": None,
            "bonus": None,
            "equity": None,
            "on_target_earnings": None,
            "benefits": None,
            "city": "London",
            "country": "UK",
            "location_resolved": "London,United Kingdom",
            "locations": json.dumps(["London,United Kingdom"]),
            "remote_eligibility_regions": None,
            "latitude": 51.5,
            "longitude": -0.12,
            "visa_sponsorship_available": None,
            "work_authorization_requirements": None,
            "security_clearance": None,
            "relocation_assistance": "False",
            "travel_required": "False",
            "travel_percentage": 0.0,
            "date_posted": None,
            "closing_date": None,
            "job_description": "Analyze business metrics across UK operations.",
        },
    ]
    return pd.DataFrame(rows)


@pytest.fixture()
def temp_settings(tmp_path: Path) -> AppSettings:
    """Create an isolated temporary AppSettings pointing to repo config."""
    base = get_settings()
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    docs_dir = tmp_path / "docs"
    return AppSettings(
        project_root=base.project_root,
        data_dir=data_dir,
        raw_dir=data_dir / "raw",
        interim_dir=data_dir / "interim",
        processed_dir=data_dir / "processed",
        models_dir=models_dir,
        docs_dir=docs_dir,
        config_path=base.config_path,
        host="127.0.0.1",
        port=8000,
        log_level="WARNING",
        config=base.config,
    )
