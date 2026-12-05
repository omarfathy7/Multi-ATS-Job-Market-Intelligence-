# 02 — Dataset, EDA & Deterministic Cleaning

Before training any model, this project performed a full programmatic audit of the raw data. Many real-world ML failures happen because engineers blindly feed uninspected columns—including shifted parser errors, currency mismatches, or leaked targets—directly into models.

---

## 1. Data Provenance & Pinned Acquisition (`ingest.py`)

The source dataset comes from Hugging Face (`NextGig-Rocks/global-job-postings-multi-ats`, **CC BY 4.0**), pinned to exact commit SHA `fc9787e07b2a9b5f11a470c503c36e854abd6378`:

- **File:** `data/raw/nextgig_jobs_2026-06.parquet` (treated strictly as **read-only immutable input**)
- **Raw Dimensions:** `112,816` rows × `47` columns (`39,789,167` bytes ≈ `39.79 MB`)
- **Verified Cryptographic Digest (SHA-256):** `b80c4d541eec3649c5b8d0143a11ddbc9a60691e1c27f6d574b501d4c9ff3f14`
- **Market Coverage:** `23` ATS platforms and `13,412` companies (`0` exact row-level duplicates, though `(company_name, title)` pairs repeat `29,768` times for multi-location or recurring roles).

### Key Acquisition Operations ([`ingest.py`](../src/job_intel/data/ingest.py))

```python
url = build_hf_download_url(repo_id, revision, filename)
# Downloads into nextgig_jobs_2026-06.parquet.part, computes sha256_file(), then replaces target atomically
```
- **What it does:** `acquire_dataset()` streams the Parquet file from Hugging Face into a temporary `.part` file via `httpx`, checks the SHA-256 checksum via `sha256_file()`, verifies row/column counts via PyArrow, writes [`source_metadata.json`](../data/raw/source_metadata.json), and atomically renames the file.
- **Why it is needed:** If a large download drops halfway through, `.part` + atomic rename prevents leaving a half-written corrupted Parquet file in `data/raw/`.

---

## 2. Exploratory Data Analysis (EDA): Verified Dataset Anomalies

Programmatic profiling (captured in [`01_data_audit_and_cleaning.ipynb`](../notebooks/01_data_audit_and_cleaning.ipynb) and [`docs/data_audit_report.md`](../docs/data_audit_report.md)) uncovered four structural realities that directly shaped the rest of the pipeline:

### A. Seven Quarantined Corrupted Columns (Column-Shifted LLM Output)
Seven columns in the raw snapshot contain misaligned, nonsensical values from upstream extraction:
- `salary_type` (contains phrases like `"Program Management"`)
- `pay_frequency` (contains benefits lists like `'["401k"]'`)
- `bonus` (contains health insurance strings like `"Medical Dental"`)
- `equity` (contains hardware like `'["laptop"]'`)
- `on_target_earnings`
- `work_authorization_requirements` (contains travel notes like `"10% travel"`)
- `security_clearance` (contains PPE/safety text like `'["Follow safety PPE"]'`)

**Decision:** All 7 columns are listed under `quarantined_columns` in `configs/settings.json` and **hard-dropped** during cleaning. Validation (`validate_cleaned_dataframe`) throws a `ValueError` if any of them ever reappear.

### B. Eight Severely Sparse Columns (<10% or Unreliable Coverage)
`years_experience_numeric` (`0.2%` non-null), `occupational_category` (`1.9%`), `visa_sponsorship_available` (`4.0%`), `industry` (`6.5%`), `function` (`6.8%`), `education_level` (`8.9%`), `closing_date`, and `date_posted` (`19.3%` non-null, meaning `80.7%` missing with future dates up to `2027-09-01`).

**Decision:** Kept out of primary supervised model features; never used for time-series forecasting or full-corpus industry prediction.

### C. Missing Not At Random (MNAR) Compensation Bias
Salary disclosure depends heavily on geography and ATS platform:
- **By Country:** Only **1.26%** of postings in India disclose salary, compared to **55.97%** in the United States and **64.01%** in Canada.
- **By ATS Platform:** Only **19.75%** of Oracle postings include pay data, versus **95.12%** on GovernmentJobs.

**Why this matters:** Any median salary figure describes *disclosed* postings rather than the entire hiring market. Furthermore, hourly-converted jobs (`n = 26,723`, centering around ~$38k–$55k annualized equivalent) and salaried jobs (`n = 17,294`, centering around ~$95k–$145k) create a **bimodal** compensation distribution (`44,017` clean annualizable USD rows total; global median **`$57,000`**, IQR **`$41,600`–`$97,521`**).

### D. Textual Target Leakage (`$140,000 - $170,000`)
Many job titles and descriptions explicitly mention pay (`"Senior Data Scientist ($140,000 - $170,000)"`, `"$45/hr"`). Without removing these strings, a salary regression model would cheat by reading the answer directly out of the job description instead of learning market skill/location valuation.

---

## 3. Deterministic Cleaning Pipeline (`cleaning.py`)

All transformations live in [`src/job_intel/data/cleaning.py`](../src/job_intel/data/cleaning.py), turning `47` raw columns into `63` audited columns (assigning sequential `job_id = 0 .. 112,815`) in `data/processed/jobs_clean.parquet`.

```mermaid
flowchart LR
  accTitle: Deterministic Cleaning Transformations
  accDescr: Steps converting raw columns into audited cleaned Parquet columns while rejecting invalid salaries and quarantined fields.
  RAW["Raw 47 Columns"] --> NFKC["normalize_text (NFKC + dash/space fold)"]
  NFKC --> DROP["Drop 7 Quarantined Columns"]
  DROP --> CANON["Canonicalize Country, US State, Work Model, Level, Skills"]
  CANON --> SAL["Normalize Clean USD Salary ($15k-$1M yr / $7.25-$500 hr * 2080)"]
  SAL --> SCRUB["scrub_salary_leakage + mask_seniority_keywords"]
  SCRUB --> OUT["Cleaned 63 Columns (112,816 rows)"]
```

### Important Cleaning Code Elements

1. **Unicode Normalization — `normalize_text(value)`**
   - *What it does:* Applies `unicodedata.normalize("NFKC", text)`, unifies exotic Unicode hyphens (like non-breaking hyphen `\u2011` in `"On‑site"`) into ASCII `-`, and collapses non-breaking whitespace (`\u202f`, `\xa0`) into single spaces.
   - *Why it matters (Authoritative Count Reconciliation):* Simple ASCII matching initially counted `74,090` US postings. NFKC normalization cleanly recovered `3` extra genuine US postings (`2` `"United\u202fStates"` + `1` `"United\xa0States"`), establishing the authoritative **`74,093` US postings** (`71,754` with parsed 2-letter US state codes).

2. **Safe JSON List Parsing & Skill Canonicalization — `parse_json_list()` & `canonicalize_skills_list()`**
   - *What it does:* Safely calls `json.loads()` (counting parse failures rather than crashing), preserves uppercase acronyms via `_ACRONYM_SKILLS` (`"sql"` -> `"SQL"`, `"aws"` -> `"AWS"`), title-cases multi-word phrases (`"customer service"` -> `"Customer Service"`), and deduplicates per posting.
   - *Impact:* Collapses `71,877` raw unique skills down to **`53,460` canonical unique skills** (`18,417` case/whitespace duplicate variants folded) across **`80,250` tagged postings** (`71.1%` of corpus).

3. **Salary Bounds & Pay Basis Normalization — `clean_postings_dataframe()`**
   - *What it does:* Keeps only `USD` rows with strictly positive, non-inverted `salary_min <= salary_max` where the midpoint falls within `[$15,000, $1,000,000]` for `yearly` (`17,294` rows) or `[$7.25, $500] * 2,080` hours/year for `hourly` (`26,723` rows), producing `annual_usd_clean` and boolean `is_clean_usd_salary`.
   - *Count Reconciliation:* Exploratory raw estimates counted `44,055` rows before rejecting `38` invalid half-zero (`salary_min = 0`) or inverted (`min > max`) rows, leaving **`44,017` authoritative clean USD rows** across **`7,347` companies**.

4. **Leakage Scrubbing & Seniority Masking — `scrub_salary_leakage()` & `mask_seniority_keywords()`**
   - *What they do:*
     - `scrub_salary_leakage("Earn $140,000 - $170,000 per year or $45/hr!")` replaces dollar numbers (`_SALARY_DOLLAR_RE`), pay rates (`_SALARY_RATE_RE`), and compensation phrases (`_SALARY_PHRASE_RE`) with `[COMP_REDACTED]`, `[RATE_REDACTED]`, and `[PAY_TERM]`.
     - `mask_seniority_keywords("Senior Staff ML Engineer (Intern friendly)")` replaces explicit rank keywords (`senior`, `staff`, `intern`, `director`, `vp`, `principal`, etc.) with `[LEVEL_MASKED]`.
   - *Why it matters:* `scrub_salary_leakage` protects **every** salary model run from reading salaries out of text; `mask_seniority_keywords` powers the Seniority Ablation test (`Macro-F1 = 0.6532`) proving the classifier still infers seniority from job duties and skills even when title keywords are hidden.

5. **Seniority Consolidation — `consolidate_job_level()`**
   - *What it does:* Maps `15` fragmented raw labels into `5` clean ordinal tiers (`Intern`, `Entry`, `Mid`, `Senior`, `Leadership`), yielding `57,410` labeled rows (`33,717` Mid, `14,594` Entry, `7,284` Senior, `1,029` Intern, `786` Leadership) and leaving `55,406` rows unlabeled.

---

## 4. Validation & Dual Warehouse Storage (`warehouse.py`)

Once cleaned, [`src/job_intel/data/warehouse.py`](../src/job_intel/data/warehouse.py) runs **strict runtime assertions** (`validate_cleaned_dataframe`) and builds three artifacts in `data/processed/`:

1. **`jobs_clean.parquet`**: Columnar analytics/ML input (fast column reads for training scripts and notebooks).
2. **`jobs.db`** (SQLite 3 with **FTS5** virtual tables + 7 B-tree indexes): Built atomically via `jobs.db.tmp` so failed builds never corrupt the live DB:
   - `jobs`: Structured metadata + cleaned JSON skills (`job_id` primary key, indexed on `country_clean`, `us_state`, `work_model_clean`, `job_level_clean`, `ats_name`, `is_clean_usd_salary`, `annual_usd_clean`).
   - `jobs_fts`: Full-Text Search virtual table indexing `title`, `company_name`, `skills_text`, and `job_description` with built-in SQLite **BM25** ranking.
   - `skill_stats`: Pre-aggregated counts and USD medians per canonical skill for instant UI queries.
3. **`analytics_summary.json`**: Precomputed KPI aggregates, `10` salary histogram bins, breakdowns by `level`, `work_model`, `us_state_top`, `top_demand`, `highest_paying`, and the `19` promoted skill clusters.

### Safe FTS5 Search Execution (`sanitize_fts5_query` & `query_jobs`)

```python
sanitize_fts5_query("C++ Python!")  # -> '"C++" "Python"'
```
- **What it does:** Splits user search queries on whitespace, strips FTS5 operator characters (`*`, `AND`, punctuation hazards like `!!!`), wraps tokens in double quotes so symbols like `C++` don't cause SQLite syntax errors, and runs a parameterized `JOIN jobs_fts` query inside `query_jobs()`.
- **Why it is needed:** Raw user punctuation fed into `MATCH ?` crashes SQLite FTS5 with `fts5: syntax error`. Sanitization makes keyword search resilient against arbitrary input while preventing SQL injection via `?` bind parameters.

---

**Next:** [03 — Feature Engineering & Leakage Control](./03_feature_engineering_and_leakage.md)

