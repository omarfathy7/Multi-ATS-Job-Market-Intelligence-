"""Deterministic data cleaning, canonicalization, leakage scrubbing, and audit metrics."""

from __future__ import annotations

import collections
import json
import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

_ACRONYM_SKILLS = {
    "sql": "SQL",
    "aws": "AWS",
    "gcp": "GCP",
    "nlp": "NLP",
    "erp": "ERP",
    "it": "IT",
    "ui": "UI",
    "ux": "UX",
    "ui/ux": "UI/UX",
    "ci/cd": "CI/CD",
    "api": "API",
    "apis": "APIs",
    "crm": "CRM",
    "hr": "HR",
    "rn": "RN",
    "cpr": "CPR",
    "lpn": "LPN",
    "bls": "BLS",
    "acls": "ACLS",
    "osha": "OSHA",
    "qa": "QA",
    "bi": "BI",
    "etl": "ETL",
    "llm": "LLM",
    "llms": "LLMs",
    "ml": "ML",
    "ai": "AI",
    "php": "PHP",
    "html": "HTML",
    "css": "CSS",
    "js": "JS",
    "sap": "SAP",
    "hipaa": "HIPAA",
    "gdpr": "GDPR",
    "soc2": "SOC2",
    "tcp/ip": "TCP/IP",
    "b2b": "B2B",
    "b2c": "B2C",
    "saas": "SaaS",
    "c++": "C++",
    "c#": "C#",
    "r": "R",
    "kpi": "KPI",
    "kpis": "KPIs",
    "pos": "POS",
    "cdl": "CDL",
    "hvac": "HVAC",
    "emr": "EMR",
    "ehr": "EHR",
    "epic": "EPIC",
    "ehr/emr": "EHR/EMR",
    "ppe": "PPE",
    "sla": "SLA",
    "sop": "SOP",
    "sops": "SOPs",
    "cad": "CAD",
    "cnc": "CNC",
    "rf": "RF",
    "qa/qc": "QA/QC",
    "devops": "DevOps",
    "nosql": "NoSQL",
    "postgresql": "PostgreSQL",
    "mysql": "MySQL",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "excel": "Excel",
    "python": "Python",
}

US_STATE_NAME_TO_CODE = {
    "alabama": "AL",
    "alaska": "AK",
    "arizona": "AZ",
    "arkansas": "AR",
    "california": "CA",
    "colorado": "CO",
    "connecticut": "CT",
    "delaware": "DE",
    "district of columbia": "DC",
    "florida": "FL",
    "georgia": "GA",
    "hawaii": "HI",
    "idaho": "ID",
    "illinois": "IL",
    "indiana": "IN",
    "iowa": "IA",
    "kansas": "KS",
    "kentucky": "KY",
    "louisiana": "LA",
    "maine": "ME",
    "maryland": "MD",
    "massachusetts": "MA",
    "michigan": "MI",
    "minnesota": "MN",
    "mississippi": "MS",
    "missouri": "MO",
    "montana": "MT",
    "nebraska": "NE",
    "nevada": "NV",
    "new hampshire": "NH",
    "new jersey": "NJ",
    "new mexico": "NM",
    "new york": "NY",
    "north carolina": "NC",
    "north dakota": "ND",
    "ohio": "OH",
    "oklahoma": "OK",
    "oregon": "OR",
    "pennsylvania": "PA",
    "rhode island": "RI",
    "south carolina": "SC",
    "south dakota": "SD",
    "tennessee": "TN",
    "texas": "TX",
    "utah": "UT",
    "vermont": "VT",
    "virginia": "VA",
    "washington": "WA",
    "west virginia": "WV",
    "wisconsin": "WI",
    "wyoming": "WY",
}
US_STATE_CODES = set(US_STATE_NAME_TO_CODE.values())

_YEARLY_UNITS = {
    "year",
    "yearly",
    "annual",
    "yr",
    "annum",
    "per annum",
    "per year",
    "annually",
}
_HOURLY_UNITS = {"hour", "hourly", "hr", "per hour", "/hr", "hrs"}
_MONTHLY_UNITS = {"month", "monthly", "mo", "per month"}
_WEEKLY_UNITS = {"week", "weekly", "wk", "per week"}
_DAILY_UNITS = {"day", "daily", "per day"}

_SALARY_DOLLAR_RE = re.compile(
    r"\$\s*\d[\d,]*(?:\.\d+)?(?:\s*[kKmM])?(?:\s*[-–to]+\s*\$?\s*\d[\d,]*(?:\.\d+)?(?:\s*[kKmM])?)?"
)
_SALARY_RATE_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:/|\s+per\s+)\s*(?:hr|hour|yr|year|annum|month|mo|wk|week)\b",
    flags=re.IGNORECASE,
)
_SALARY_PHRASE_RE = re.compile(
    r"\b(?:hourly\s+(?:rate|wage|pay)|annual\s+salary|base\s+salary(?:\s+range)?|compensation\s+range)\b",
    flags=re.IGNORECASE,
)

_SENIORITY_MASK_RE = re.compile(
    r"\b(?:intern(?:ship)?|entry(?:-level)?|jr\.?|junior|mid(?:-level)?|senior|sr\.?|lead|staff|principal|director|vp|vice\s+president|executive|chief|head\s+of|manager)\b",
    flags=re.IGNORECASE,
)

_SENIORITY_CONSOLIDATION = {
    "Intern": "Intern",
    "Entry": "Entry",
    "Junior": "Entry",
    "Mid": "Mid",
    "Professional": "Mid",
    "Senior": "Senior",
    "Lead": "Senior",
    "Staff": "Senior",
    "Principal": "Senior",
    "Senior Associate": "Senior",
    "Director": "Leadership",
    "VP": "Leadership",
    "Executive": "Leadership",
    "Manager": "Leadership",
    "Senior Manager": "Leadership",
}


def normalize_text(value: Any) -> str:
    """Normalize Unicode punctuation/whitespace cleanly without dropping empty strings."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    for dash in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"):
        text = text.replace(dash, "-")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_json_list(value: Any) -> tuple[list[str], bool]:
    """Safely parse a JSON-encoded list of strings. Returns (items, had_parse_error)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return [], False
    if isinstance(value, list):
        return [normalize_text(x) for x in value if normalize_text(x)], False
    raw = str(value).strip()
    if not raw:
        return [], False
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return [], True
    if not isinstance(parsed, list):
        return [], True
    items = [normalize_text(item) for item in parsed if normalize_text(item)]
    return items, False


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize a skill string while preserving uppercase acronyms and clean casing."""
    cleaned = normalize_text(raw_skill)
    if not cleaned:
        return ""
    low = cleaned.lower()
    if low in _ACRONYM_SKILLS:
        return _ACRONYM_SKILLS[low]
    words = []
    for tok in cleaned.split(" "):
        t_low = tok.lower()
        if t_low in _ACRONYM_SKILLS:
            words.append(_ACRONYM_SKILLS[t_low])
        elif tok.isupper() and 2 <= len(tok) <= 5:
            words.append(tok)
        else:
            words.append(tok[:1].upper() + tok[1:].lower())
    return " ".join(words)


def canonicalize_skills_list(skills: list[str]) -> list[str]:
    """Deduplicate and canonicalize a list of skill strings preserving order."""
    seen: set[str] = set()
    out: list[str] = []
    for item in skills:
        canon = canonicalize_skill(item)
        if canon and canon.lower() not in seen:
            seen.add(canon.lower())
            out.append(canon)
    return out


def canonicalize_country(raw_country: Any, aliases: dict[str, str]) -> str | None:
    """Map country synonyms to canonical names and filter obvious address/ZIP noise."""
    cleaned = normalize_text(raw_country)
    if not cleaned:
        return None
    low = cleaned.lower()
    if low in aliases:
        return aliases[low]
    # Filter obvious ZIP codes, state+ZIP strings, floor numbers, or single-symbol garbage
    if re.fullmatch(r"\d+", cleaned):
        return None
    if re.search(r"\b\d{5}\b", cleaned):
        return None
    if low in {"level 0", "ni", "bcn", "rmz infin", "kantharyar officetower", "??"}:
        return None
    return cleaned


def extract_us_state(location_resolved: Any, country_canonical: str | None) -> str | None:
    """Extract 2-letter US state code from location_resolved when country is United States."""
    if country_canonical != "United States":
        return None
    loc = normalize_text(location_resolved)
    if not loc:
        return None
    parts = [p.strip() for p in loc.split(",") if p.strip()]
    for part in parts:
        up = part.upper()
        if up in US_STATE_CODES:
            return up
        low = part.lower()
        if low in US_STATE_NAME_TO_CODE:
            return US_STATE_NAME_TO_CODE[low]
    return None


def canonicalize_work_model(raw_wm: Any, work_model_map: dict[str, str]) -> str | None:
    """Canonicalize work_model spelling/hyphen variants; return None for unknown/junk."""
    cleaned = normalize_text(raw_wm)
    if not cleaned:
        return None
    return work_model_map.get(cleaned.lower())


def canonicalize_employment_type(raw_emp: Any) -> str | None:
    """Normalize common employment_type casing and synonyms."""
    cleaned = normalize_text(raw_emp)
    if not cleaned:
        return None
    low = cleaned.lower()
    if "|" in low or "," in low:
        return "Multiple / Flexible"
    if low in {"full-time", "full time", "fulltime"}:
        return "Full-time"
    if low in {"part-time", "part time", "parttime"}:
        return "Part-time"
    if low in {"contract", "contractor", "temporary", "temp"}:
        return "Contract"
    if low in {"intern", "internship"}:
        return "Internship"
    if low in {"freelance"}:
        return "Freelance"
    if low in {"per diem", "casual", "seasonal"}:
        return "Seasonal / Casual"
    return cleaned


def canonicalize_rate_unit(raw_unit: Any) -> str | None:
    """Normalize salary_rate_unit to yearly/hourly/monthly/weekly/daily/other."""
    cleaned = normalize_text(raw_unit).lower()
    if not cleaned:
        return None
    if cleaned in _YEARLY_UNITS:
        return "yearly"
    if cleaned in _HOURLY_UNITS:
        return "hourly"
    if cleaned in _MONTHLY_UNITS:
        return "monthly"
    if cleaned in _WEEKLY_UNITS:
        return "weekly"
    if cleaned in _DAILY_UNITS:
        return "daily"
    return "other"


def consolidate_job_level(raw_level: Any) -> str | None:
    """Consolidate 15 raw job_level_normalized labels into 5 balanced seniority tiers."""
    cleaned = normalize_text(raw_level)
    if not cleaned:
        return None
    return _SENIORITY_CONSOLIDATION.get(cleaned)


def scrub_salary_leakage(text: Any) -> str:
    """Mask explicit dollar amounts and compensation rate tokens before salary modeling."""
    cleaned = normalize_text(text)
    if not cleaned:
        return ""
    cleaned = _SALARY_DOLLAR_RE.sub(" [COMP_REDACTED] ", cleaned)
    cleaned = _SALARY_RATE_RE.sub(" [RATE_REDACTED] ", cleaned)
    cleaned = _SALARY_PHRASE_RE.sub(" [PAY_TERM] ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def mask_seniority_keywords(text: Any) -> str:
    """Mask explicit seniority/rank words for title-masking ablation studies."""
    cleaned = normalize_text(text)
    if not cleaned:
        return ""
    cleaned = _SENIORITY_MASK_RE.sub(" [LEVEL_MASKED] ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def clean_postings_dataframe(
    raw_df: pd.DataFrame, cleaning_cfg: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Apply deterministic cleaning and normalization to the raw Multi-ATS DataFrame.

    Returns (cleaned_df, audit_metrics). Raw input DataFrame is never mutated in place.
    """
    df = raw_df.copy()
    quarantined = set(cleaning_cfg["quarantined_columns"])
    country_aliases = {k.lower(): v for k, v in cleaning_cfg["country_aliases"].items()}
    work_model_map = {k.lower(): v for k, v in cleaning_cfg["work_model_map"].items()}
    bounds = cleaning_cfg["salary_bounds"]

    # Track raw audit facts before dropping quarantined columns
    raw_row_count = len(df)
    raw_col_count = len(df.columns)
    exact_dupes = int(df.duplicated().sum())
    company_title_loc_dupes = int(
        df.duplicated(subset=["company_name", "title", "location_resolved"]).sum()
    )
    company_title_dupes = int(df.duplicated(subset=["company_name", "title"]).sum())
    jd_dupes = int(df.duplicated(subset=["job_description"]).sum())

    missing_summary = {
        col: {
            "non_null": int(df[col].notna().sum()),
            "null_pct": round(float(df[col].isna().mean() * 100), 2),
            "nunique": int(df[col].nunique(dropna=True)),
        }
        for col in df.columns
    }

    # Drop quarantined corrupted columns from processed analytical table
    cols_to_drop = [c for c in quarantined if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    # Text normalization on core identifiers/descriptions
    for text_col in ["title", "normalized_title", "company_name", "ats_name", "job_description"]:
        if text_col in df.columns:
            df[text_col] = df[text_col].map(normalize_text)

    df["ats_clean"] = df["ats_name"].replace("", "Unknown")
    df["country_clean"] = df["country"].map(lambda x: canonicalize_country(x, country_aliases))
    df["us_state"] = [
        extract_us_state(loc, ctry)
        for loc, ctry in zip(df["location_resolved"], df["country_clean"], strict=False)
    ]
    df["work_model_clean"] = df["work_model"].map(
        lambda x: canonicalize_work_model(x, work_model_map)
    )
    df["employment_type_clean"] = df["employment_type"].map(canonicalize_employment_type)
    df["job_level_clean"] = df["job_level_normalized"].map(consolidate_job_level)

    # JSON list parsing + skill canonicalization
    skill_parse_errors = 0
    raw_skill_counter: collections.Counter[str] = collections.Counter()
    canon_skill_lists: list[str] = []
    skill_counts: list[int] = []

    for val in df["skills_required"]:
        items, err = parse_json_list(val)
        if err:
            skill_parse_errors += 1
        for item in items:
            raw_skill_counter[item] += 1
        canon_items = canonicalize_skills_list(items)
        canon_skill_lists.append(json.dumps(canon_items, ensure_ascii=False))
        skill_counts.append(len(canon_items))

    df["skills_clean_json"] = canon_skill_lists
    df["skills_count"] = np.array(skill_counts, dtype=np.int32)

    # Parse other reliable JSON list fields into normalized plain text snippets for ML & search
    json_text_errors: dict[str, int] = {}
    for list_col, text_out_col in [
        ("minimum_qualifications", "min_qual_text"),
        ("preferred_qualifications", "pref_qual_text"),
        ("responsibilities", "responsibilities_text"),
        ("benefits", "benefits_text"),
    ]:
        errs = 0
        texts: list[str] = []
        for val in df[list_col]:
            items, err = parse_json_list(val)
            if err:
                errs += 1
            texts.append("; ".join(items))
        json_text_errors[list_col] = errs
        df[text_out_col] = texts

    # Salary normalization and sanity filtering
    smin = pd.to_numeric(df["salary_min"], errors="coerce")
    smax = pd.to_numeric(df["salary_max"], errors="coerce")
    has_any_sal = smin.notna() | smax.notna()
    nonpositive = (smin <= 0) | (smax <= 0)
    inverted = smin.notna() & smax.notna() & (smin > smax)
    invalid_sal = has_any_sal & (nonpositive | inverted)

    sal_mid = np.where(
        smin.notna() & smax.notna(),
        0.5 * (smin + smax),
        np.where(smin.notna(), smin, smax),
    )
    sal_mid = np.where(invalid_sal, np.nan, sal_mid)

    currency_clean = df["salary_currency"].map(
        lambda x: normalize_text(x).upper() if normalize_text(x) else None
    )
    unit_clean = df["salary_rate_unit"].map(canonicalize_rate_unit)

    is_usd_yearly = (
        (currency_clean == "USD")
        & (unit_clean == "yearly")
        & (sal_mid >= bounds["annual_min_usd"])
        & (sal_mid <= bounds["annual_max_usd"])
    )
    is_usd_hourly = (
        (currency_clean == "USD")
        & (unit_clean == "hourly")
        & (sal_mid >= bounds["hourly_min_usd"])
        & (sal_mid <= bounds["hourly_max_usd"])
    )

    annual_usd = np.full(len(df), np.nan, dtype=np.float64)
    annual_usd = np.where(is_usd_yearly, sal_mid, annual_usd)
    annual_usd = np.where(is_usd_hourly, sal_mid * float(bounds["hours_per_year"]), annual_usd)

    pay_basis = np.where(is_usd_yearly, "yearly", np.where(is_usd_hourly, "hourly", None))

    df["salary_currency_clean"] = currency_clean
    df["salary_unit_clean"] = unit_clean
    df["salary_midpoint_raw"] = sal_mid
    df["salary_invalid_flag"] = invalid_sal
    df["pay_basis_clean"] = pay_basis
    df["annual_usd_clean"] = annual_usd
    df["is_clean_usd_salary"] = pd.notna(annual_usd)

    # Leakage-scrubbed text columns & stable integer row_id
    df["job_description_scrubbed"] = df["job_description"].map(scrub_salary_leakage)
    df["min_qual_scrubbed"] = df["min_qual_text"].map(scrub_salary_leakage)
    df.insert(0, "job_id", np.arange(1, len(df) + 1, dtype=np.int64))

    # Build canonical skill counter after normalization
    canon_counter: collections.Counter[str] = collections.Counter()
    for raw_js in canon_skill_lists:
        for sk in json.loads(raw_js):
            canon_counter[sk] += 1

    # Salary availability bias metrics (MNAR check)
    df["has_any_salary"] = has_any_sal
    top_countries = df["country_clean"].value_counts().head(10).index.tolist()
    sal_bias_country = {
        str(c): {
            "count": int((df["country_clean"] == c).sum()),
            "salary_rate_pct": round(
                float(df.loc[df["country_clean"] == c, "has_any_salary"].mean() * 100), 2
            ),
        }
        for c in top_countries
    }
    top_ats = df["ats_clean"].value_counts().head(12).index.tolist()
    sal_bias_ats = {
        str(a): {
            "count": int((df["ats_clean"] == a).sum()),
            "salary_rate_pct": round(
                float(df.loc[df["ats_clean"] == a, "has_any_salary"].mean() * 100), 2
            ),
        }
        for a in top_ats
    }

    clean_usd_series = df.loc[df["is_clean_usd_salary"], "annual_usd_clean"]
    audit_metrics: dict[str, Any] = {
        "raw_rows": raw_row_count,
        "raw_columns": raw_col_count,
        "processed_columns": len(df.columns),
        "quarantined_columns_dropped": sorted(cols_to_drop),
        "exact_row_duplicates": exact_dupes,
        "company_title_location_duplicates": company_title_loc_dupes,
        "company_title_duplicates": company_title_dupes,
        "job_description_duplicates": jd_dupes,
        "unique_companies": int(df["company_name"].nunique()),
        "unique_ats_platforms": int(df["ats_name"].replace("", np.nan).nunique(dropna=True)),
        "raw_unique_countries": int(raw_df["country"].nunique(dropna=True)),
        "clean_unique_countries": int(df["country_clean"].nunique(dropna=True)),
        "us_postings_clean": int((df["country_clean"] == "United States").sum()),
        "us_state_populated_in_us": int(df["us_state"].notna().sum()),
        "work_model_clean_counts": {
            str(k): int(v) for k, v in df["work_model_clean"].value_counts(dropna=False).items()
        },
        "job_level_clean_counts": {
            str(k): int(v) for k, v in df["job_level_clean"].value_counts(dropna=False).items()
        },
        "skills_audit": {
            "rows_with_skills": int((df["skills_count"] > 0).sum()),
            "parse_errors": int(skill_parse_errors),
            "raw_unique_skills": len(raw_skill_counter),
            "canonical_unique_skills": len(canon_counter),
            "top_15_canonical_skills": [
                {"skill": s, "count": int(c)} for s, c in canon_counter.most_common(15)
            ],
        },
        "json_list_parse_errors": json_text_errors,
        "salary_audit": {
            "rows_with_any_salary": int(has_any_sal.sum()),
            "invalid_nonpositive_or_inverted": int(invalid_sal.sum()),
            "clean_usd_yearly_rows": int(is_usd_yearly.sum()),
            "clean_usd_hourly_rows": int(is_usd_hourly.sum()),
            "clean_usd_total_rows": int(df["is_clean_usd_salary"].sum()),
            "clean_usd_unique_companies": int(
                df.loc[df["is_clean_usd_salary"], "company_name"].nunique()
            ),
            "clean_usd_us_state_rows": int(
                df.loc[df["is_clean_usd_salary"], "us_state"].notna().sum()
            ),
            "annual_usd_quantiles": {
                str(q): round(float(v), 2)
                for q, v in clean_usd_series.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).items()
            },
            "disclosure_bias_by_country": sal_bias_country,
            "disclosure_bias_by_ats": sal_bias_ats,
        },
        "column_missingness": missing_summary,
    }
    df = df.drop(columns=["has_any_salary"])
    return df, audit_metrics


def render_audit_markdown(audit: dict[str, Any], source_meta: dict[str, Any]) -> str:
    """Render programmatic data-quality audit metrics as a concise Markdown report."""
    sal = audit["salary_audit"]
    sk = audit["skills_audit"]
    lines = [
        "# Programmatic Data Quality Audit Report",
        "",
        "Generated directly from executable inspection of the pinned raw dataset.",
        "",
        "## 1. Source & Integrity",
        f"- **Dataset:** `{source_meta.get('repo_id', 'NextGig-Rocks/global-job-postings-multi-ats')}`",
        f"- **Pinned Revision SHA:** `{source_meta.get('revision', 'unknown')}`",
        f"- **SHA-256:** `{source_meta.get('sha256', 'unknown')}`",
        f"- **Dimensions:** `{audit['raw_rows']:,}` rows × `{audit['raw_columns']}` raw columns (`{audit['processed_columns']}` cleaned columns)",
        f"- **Exact Duplicates:** `{audit['exact_row_duplicates']:,}` full rows | `{audit['job_description_duplicates']:,}` descriptions | `{audit['company_title_location_duplicates']:,}` `(company, title, location_resolved)` tuples",
        "",
        "## 2. Quarantined Corrupted Columns (Excluded)",
        f"- Dropped shifted/mismatched LLM-parsed fields: `{', '.join(audit['quarantined_columns_dropped'])}`",
        "",
        "## 3. Canonicalization & Coverage Summary",
        f"- **Companies:** `{audit['unique_companies']:,}` unique (`23` ATS platforms)",
        f"- **Countries:** `{audit['raw_unique_countries']}` raw unique strings → `{audit['clean_unique_countries']}` canonical countries (`{audit['us_postings_clean']:,}` US postings, `{audit['us_state_populated_in_us']:,}` with parsed 2-letter US state)",
        f"- **Work Model Clean Distribution:** `{audit['work_model_clean_counts']}`",
        f"- **Seniority Clean Distribution:** `{audit['job_level_clean_counts']}`",
        f"- **Skills JSON Lists:** `{sk['rows_with_skills']:,}` non-empty rows (`{sk['parse_errors']}` parse errors); `{sk['raw_unique_skills']:,}` raw unique → `{sk['canonical_unique_skills']:,}` canonical unique skills",
        "",
        "## 4. Annualized USD Salary Normalization & MNAR Bias",
        f"- Raw rows with `salary_min` or `salary_max`: `{sal['rows_with_any_salary']:,}` (`{sal['invalid_nonpositive_or_inverted']:,}` non-positive or inverted excluded)",
        f"- Clean annualizable USD rows: **`{sal['clean_usd_total_rows']:,}`** (`{sal['clean_usd_yearly_rows']:,}` yearly `[$15k–$1M]` + `{sal['clean_usd_hourly_rows']:,}` hourly `[$7.25–$500] × 2,080`) across `{sal['clean_usd_unique_companies']:,}` companies",
        f"- Annualized USD quantiles: `{sal['annual_usd_quantiles']}`",
        "",
        "### Disclosure Bias by Country (Top 10)",
        "| Country | Total Postings | Salary Disclosed (%) |",
        "|---|---:|---:|",
    ]
    for c, stats in sal["disclosure_bias_by_country"].items():
        lines.append(f"| {c} | {stats['count']:,} | {stats['salary_rate_pct']:.2f}% |")
    lines += [
        "",
        "### Disclosure Bias by ATS Platform (Top 12)",
        "| ATS Platform | Total Postings | Salary Disclosed (%) |",
        "|---|---:|---:|",
    ]
    for a, stats in sal["disclosure_bias_by_ats"].items():
        lines.append(f"| {a} | {stats['count']:,} | {stats['salary_rate_pct']:.2f}% |")
    return "\n".join(lines) + "\n"
