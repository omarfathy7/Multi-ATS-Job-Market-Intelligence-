"""FastAPI integration and end-to-end pipeline-to-UI tests."""

from __future__ import annotations

import json

import pandas as pd
from fastapi.testclient import TestClient

from job_intel.api.app import create_app
from job_intel.data.warehouse import run_warehouse_pipeline
from job_intel.ml.salary import train_and_evaluate_salary_model
from job_intel.ml.seniority import train_and_evaluate_seniority_model
from job_intel.ml.skills_and_search import train_retrieval_and_skills


def _build_e2e_synthetic_parquet(raw_path) -> None:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    levels = ["Intern", "Entry", "Mid", "Senior", "Director"]
    rows = []
    for c in range(15):
        for r in range(8):
            lvl = levels[(c + r) % len(levels)]
            is_hourly = lvl in {"Intern", "Entry"}
            base_sal = {
                "Intern": 19.0,
                "Entry": 23.0,
                "Mid": 92000.0,
                "Senior": 148000.0,
                "Director": 210000.0,
            }[lvl]
            skills = (
                ["Python", "SQL", "Docker"]
                if lvl in {"Mid", "Senior", "Director"}
                else ["Customer Service", "Excel"]
            )
            rows.append(
                {
                    "title": f"{lvl} Engineer {r}",
                    "normalized_title": f"{lvl} Engineer",
                    "company_name": f"Co_{c}",
                    "ats_name": "Workday" if c % 2 == 0 else "Greenhouse",
                    "industry": None,
                    "function": None,
                    "occupational_category": None,
                    "employment_type": "Full-time",
                    "work_model": "Remote" if r % 2 == 0 else "On-site",
                    "schedule": None,
                    "shift": None,
                    "experience_level": lvl,
                    "job_level_normalized": lvl,
                    "years_experience_numeric": None,
                    "education_level": None,
                    "skills_required": json.dumps(skills),
                    "minimum_qualifications": json.dumps(["Relevant degree or experience"]),
                    "preferred_qualifications": None,
                    "responsibilities": json.dumps(["Build reliable systems"]),
                    "certifications": None,
                    "languages_required": None,
                    "salary_min": base_sal * 0.9,
                    "salary_max": base_sal * 1.1,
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
                    "job_description": f"Deliver {lvl} work using {' '.join(skills)}.",
                }
            )
    pd.DataFrame(rows).to_parquet(raw_path, index=False)


def test_full_e2e_pipeline_api_and_pages(temp_settings) -> None:
    _build_e2e_synthetic_parquet(temp_settings.raw_parquet_path)
    temp_settings.config["ml"]["skill_cluster_min_df"] = 2
    temp_settings.config["ml"]["skill_cluster_k_candidates"] = [3, 4]
    temp_settings.config["ml"]["retrieval_svd_dims"] = 10

    run_warehouse_pipeline(temp_settings)
    clean_df = pd.read_parquet(temp_settings.clean_parquet_path)

    sal_rep = train_and_evaluate_salary_model(clean_df, temp_settings)
    sen_rep = train_and_evaluate_seniority_model(clean_df, temp_settings)
    ret_rep = train_retrieval_and_skills(clean_df, temp_settings)
    temp_settings.registry_path.write_text(
        json.dumps(
            {
                "trained_at_utc": "2026-12-04T00:00:00Z",
                "dataset_revision": "test-sha",
                "salary_model": sal_rep,
                "seniority_model": sen_rep,
                "retrieval_and_skills": ret_rep,
            }
        ),
        encoding="utf-8",
    )

    app = create_app(temp_settings)
    with TestClient(app) as client:
        # Health & Models
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["warehouse_ready"] is True
        assert h.json()["models_loaded"] == {
            "salary_model": True,
            "seniority_model": True,
            "hybrid_search": True,
        }
        assert client.get("/api/v1/models").status_code == 200

        # Analytics endpoints (unfiltered + filtered)
        assert client.get("/api/v1/analytics/overview").status_code == 200
        ov_f = client.get("/api/v1/analytics/overview?country=United+States&work_model=Remote")
        assert ov_f.status_code == 200
        ov_data = ov_f.json()
        assert ov_data["filtered"] is True
        assert ov_data["country_distribution"][0]["count"] == ov_data["kpis"]["total_postings"]
        assert [w["label"] for w in ov_data["work_model_distribution"]] == ["Remote"]

        assert client.get("/api/v1/analytics/salaries").status_code == 200
        sal_f = client.get("/api/v1/analytics/salaries?pay_basis=yearly&job_level=Senior")
        assert sal_f.status_code == 200
        assert all(row["level"] == "Senior" for row in sal_f.json()["by_level"])
        sk = client.get("/api/v1/analytics/skills?q=Python")
        assert sk.status_code == 200
        assert len(sk.json()["search_matches"]) >= 1

        # SQLite FTS5 Search
        sr = client.get("/api/v1/jobs/search?q=Python&limit=5")
        assert sr.status_code == 200
        assert sr.json()["total"] > 0

        # Hybrid Semantic Search & Skill Gap (plus zero-match filtered edge case)
        sim = client.post(
            "/api/v1/search/similar",
            json={"query_text": "Python engineer", "user_skills": ["Python"], "top_k": 5},
        )
        assert sim.status_code == 200
        assert len(sim.json()["results"]) == 5

        sim_empty = client.post(
            "/api/v1/search/similar",
            json={
                "query_text": "Python engineer",
                "user_skills": ["python"],
                "country": "NoSuchCountry",
            },
        )
        assert sim_empty.status_code == 200
        assert sim_empty.json()["results"] == []
        assert sim_empty.json()["user_skills_canonical"] == ["Python"]

        # ML Inference (including lowercase state normalization) + validation error check
        ps = client.post(
            "/api/v1/predict/salary",
            json={"title": "Senior Engineer", "skills": ["Python", "SQL"], "us_state": "TX"},
        )
        assert ps.status_code == 200
        assert ps.json()["predicted_annual_usd"] >= 15000.0
        ps_lower = client.post(
            "/api/v1/predict/salary",
            json={"title": "Senior Engineer", "skills": ["Python", "SQL"], "us_state": "tx"},
        )
        assert ps_lower.status_code == 200
        assert ps_lower.json()["predicted_annual_usd"] == ps.json()["predicted_annual_usd"]

        pl = client.post(
            "/api/v1/predict/level",
            json={"title": "Senior Engineer", "skills": ["Python", "SQL"]},
        )
        assert pl.status_code == 200
        assert "probabilities" in pl.json()

        bad = client.post("/api/v1/predict/salary", json={"title": ""})
        assert bad.status_code == 422

        # All 5 HTML SSR views
        for route in ["/", "/salaries", "/skills", "/search", "/predict"]:
            page = client.get(route)
            assert page.status_code == 200
            assert "Snapshot Scope" in page.text
