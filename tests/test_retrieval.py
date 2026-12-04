"""Unit tests for skills clustering, PMI co-occurrence, and hybrid retrieval."""

from __future__ import annotations

import json

import pandas as pd

from job_intel.data.cleaning import clean_postings_dataframe
from job_intel.data.warehouse import build_sqlite_warehouse
from job_intel.ml.skills_and_search import HybridSearchEngine, train_retrieval_and_skills


def test_hybrid_retrieval_and_skill_gap(temp_settings) -> None:
    rows = []
    specs = [
        ("Data Scientist", ["Python", "SQL", "Machine Learning", "PyTorch"], "Remote", "Mid"),
        ("ML Engineer", ["Python", "SQL", "Docker", "Kubernetes"], "Hybrid", "Senior"),
        ("Registered Nurse", ["Patient Care", "EMR", "CPR", "Triage"], "On-site", "Mid"),
        ("Store Cashier", ["Customer Service", "POS", "Cash Handling"], "On-site", "Entry"),
    ]
    for copy_idx in range(15):
        for title, skills, wm, lvl in specs:
            rows.append(
                {
                    "title": f"{title} {copy_idx}",
                    "normalized_title": title,
                    "company_name": f"Org_{copy_idx}",
                    "ats_name": "Workday",
                    "employment_type": "Full-time",
                    "work_model": wm,
                    "experience_level": lvl,
                    "job_level_normalized": lvl,
                    "skills_required": json.dumps(skills),
                    "minimum_qualifications": json.dumps(["Relevant experience"]),
                    "preferred_qualifications": None,
                    "responsibilities": json.dumps(["Core role tasks"]),
                    "certifications": None,
                    "languages_required": None,
                    "salary_min": 80000.0 if lvl != "Entry" else 18.0,
                    "salary_max": 100000.0 if lvl != "Entry" else 22.0,
                    "salary_currency": "USD",
                    "salary_rate_unit": "year" if lvl != "Entry" else "hour",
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
                    "job_description": f"Work as {title} focusing on {', '.join(skills)}.",
                    "industry": None,
                    "function": None,
                    "occupational_category": None,
                    "schedule": None,
                    "shift": None,
                    "years_experience_numeric": None,
                    "education_level": None,
                }
            )

    raw_df = pd.DataFrame(rows)
    clean_df, _ = clean_postings_dataframe(raw_df, temp_settings.config["cleaning"])
    temp_settings.processed_dir.mkdir(parents=True, exist_ok=True)
    temp_settings.config["ml"]["skill_cluster_min_df"] = 2
    temp_settings.config["ml"]["skill_cluster_k_candidates"] = [3, 4]
    temp_settings.config["ml"]["retrieval_svd_dims"] = 12

    build_sqlite_warehouse(clean_df, temp_settings.sqlite_db_path)
    report = train_retrieval_and_skills(clean_df, settings=temp_settings)

    assert report["retrieval"]["corpus_size"] == len(clean_df)
    assert report["clustering"]["selected_k"] in {3, 4}

    engine = HybridSearchEngine(temp_settings.models_dir, temp_settings.sqlite_db_path)
    res = engine.search_similar(
        query_text="machine learning python data modeling",
        user_skills=["Python"],
        top_k=5,
    )
    assert len(res["results"]) == 5
    top_titles = [r["title"] for r in res["results"]]
    assert any("Data Scientist" in t or "ML Engineer" in t for t in top_titles)
    gap_names = {g["skill"] for g in res["skill_gap"]}
    assert "SQL" in gap_names
    assert "Python" not in gap_names
