"""Edge-case, validation failure, and query filter tests."""

from __future__ import annotations

import json

import pytest

from job_intel.data.cleaning import clean_postings_dataframe
from job_intel.data.warehouse import build_sqlite_warehouse, query_jobs, validate_cleaned_dataframe


def test_validation_rejects_quarantined_and_out_of_bounds(sample_raw_df, cleaning_cfg) -> None:
    cleaned, _ = clean_postings_dataframe(sample_raw_df, cleaning_cfg)

    bad_quar = cleaned.copy()
    bad_quar["bonus"] = "leaked"
    with pytest.raises(ValueError, match="Quarantined"):
        validate_cleaned_dataframe(bad_quar, cleaning_cfg)

    bad_wm = cleaned.copy()
    bad_wm.loc[0, "work_model_clean"] = "Teleport"
    with pytest.raises(ValueError, match="work_model"):
        validate_cleaned_dataframe(bad_wm, cleaning_cfg)

    bad_sal = cleaned.copy()
    bad_sal.loc[0, "is_clean_usd_salary"] = True
    bad_sal.loc[0, "annual_usd_clean"] = 5.0
    with pytest.raises(ValueError, match="bounds"):
        validate_cleaned_dataframe(bad_sal, cleaning_cfg)

    bad_id = cleaned.copy()
    bad_id["job_id"] = 1
    with pytest.raises(ValueError, match="job_id"):
        validate_cleaned_dataframe(bad_id, cleaning_cfg)


def test_sqlite_query_filters_and_pagination(sample_raw_df, cleaning_cfg, tmp_path) -> None:
    cleaned, _ = clean_postings_dataframe(sample_raw_df, cleaning_cfg)
    db_path = tmp_path / "filter_test.db"
    build_sqlite_warehouse(cleaned, db_path)

    total_all, items_all = query_jobs(db_path, limit=2, offset=0)
    assert total_all == 3
    assert len(items_all) == 2

    total_us, items_us = query_jobs(db_path, country="United States", work_model="Remote")
    assert total_us == 1
    assert items_us[0]["title"].startswith("Senior Data Scientist")

    total_sal, items_sal = query_jobs(db_path, min_usd=100000.0, max_usd=200000.0)
    assert total_sal == 1
    assert items_sal[0]["annual_usd_clean"] == 155000.0

    # Punctuation-only FTS query should safely fall back without SQLite FTS syntax error
    total_punct, _ = query_jobs(db_path, q="!!! ???")
    assert total_punct == 3
    assert isinstance(json.loads(cleaned.loc[0, "skills_clean_json"]), list)
