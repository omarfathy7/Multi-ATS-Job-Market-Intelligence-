"""Unit tests for deterministic data cleaning, canonicalization, and validation."""

from __future__ import annotations

import json

from job_intel.data.cleaning import (
    canonicalize_country,
    canonicalize_skill,
    canonicalize_work_model,
    clean_postings_dataframe,
    extract_us_state,
    mask_seniority_keywords,
    parse_json_list,
    scrub_salary_leakage,
)
from job_intel.data.warehouse import (
    build_sqlite_warehouse,
    sanitize_fts5_query,
    validate_cleaned_dataframe,
)


def test_country_and_state_canonicalization(cleaning_cfg: dict) -> None:
    aliases = {k.lower(): v for k, v in cleaning_cfg["country_aliases"].items()}
    assert canonicalize_country("USA", aliases) == "United States"
    assert canonicalize_country("United States of America", aliases) == "United States"
    assert canonicalize_country("UK", aliases) == "United Kingdom"
    assert canonicalize_country("FL 33952", aliases) is None
    assert canonicalize_country("408533", aliases) is None
    assert extract_us_state("Austin,Texas,United States", "United States") == "TX"
    assert extract_us_state("Chicago,IL,United States", "United States") == "IL"
    assert extract_us_state("London,United Kingdom", "United Kingdom") is None


def test_skill_and_work_model_canonicalization(cleaning_cfg: dict) -> None:
    wm_map = {k.lower(): v for k, v in cleaning_cfg["work_model_map"].items()}
    assert canonicalize_work_model("On\u2011site", wm_map) == "On-site"
    assert canonicalize_work_model("ONSITE", wm_map) == "On-site"
    assert canonicalize_work_model("??", wm_map) is None

    assert canonicalize_skill("python") == "Python"
    assert canonicalize_skill("sql") == "SQL"
    assert canonicalize_skill("customer service") == "Customer Service"
    assert parse_json_list('["A", "B"]') == (["A", "B"], False)
    assert parse_json_list("{bad") == ([], True)


def test_leakage_scrubbing_and_seniority_masking() -> None:
    scrubbed = scrub_salary_leakage("Earn $140,000 - $170,000 per year or $45/hr!")
    assert "$140,000" not in scrubbed
    assert "$45" not in scrubbed
    assert "[COMP_REDACTED]" in scrubbed

    masked = mask_seniority_keywords("Senior Staff ML Engineer (Intern friendly)")
    assert "senior" not in masked.lower()
    assert "staff" not in masked.lower()
    assert "intern" not in masked.lower()


def test_clean_postings_pipeline_and_sqlite_fts(sample_raw_df, cleaning_cfg, tmp_path) -> None:
    cleaned, audit = clean_postings_dataframe(sample_raw_df, cleaning_cfg)
    validate_cleaned_dataframe(cleaned, cleaning_cfg)

    # Quarantined columns must be removed
    for col in cleaning_cfg["quarantined_columns"]:
        assert col not in cleaned.columns

    # Row 0: annual USD 155,000; Row 1: hourly 20*2080 = 41,600; Row 2: yearly 36 fails bounds
    assert bool(cleaned.loc[0, "is_clean_usd_salary"]) is True
    assert cleaned.loc[0, "annual_usd_clean"] == 155000.0
    assert bool(cleaned.loc[1, "is_clean_usd_salary"]) is True
    assert cleaned.loc[1, "annual_usd_clean"] == 41600.0
    assert bool(cleaned.loc[2, "is_clean_usd_salary"]) is False

    # Row 0 deduplicated python variants cleanly
    assert json.loads(cleaned.loc[0, "skills_clean_json"]) == [
        "Python",
        "SQL",
        "Machine Learning",
    ]
    assert audit["skills_audit"]["parse_errors"] == 1

    db_path = tmp_path / "jobs_test.db"
    build_sqlite_warehouse(cleaned, db_path)
    assert db_path.exists()
    assert sanitize_fts5_query("C++ Python!") == '"C++" "Python"'
