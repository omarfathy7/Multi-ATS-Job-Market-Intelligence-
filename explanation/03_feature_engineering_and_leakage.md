# 03 — Feature Engineering & Leakage Control

In applied machine learning, **how you split and transform data often matters more than which estimator you pick**. A model that gets 95% accuracy in development because company names leaked across folds or `$150,000` stayed inside the job description will fail in real usage. This guide explains the guards implemented in [`features.py`](../src/job_intel/ml/features.py) and our model trainers.

---

## 1. Why Standard Random Splits Fail Here (`GroupShuffleSplit` & `GroupKFold`)

Across `112,816` postings:
- There are `13,412` unique companies, and the **top 100 employers account for 29.3%** of all postings.
- Identical `(company_name, title)` combinations appear **`29,768` times** (for example, the same company posting the same role template across dozens of cities).

If we used a standard random `train_test_split`, copies of almost identical postings from the *same company* would land in both train and test sets. The model would memorize boilerplate phrases unique to `"Acme Corp"` instead of generalizing to new employers.

### Solution: Strict Company-Grouped Splits

- **Train / Held-Out Test Split:** Uses `GroupShuffleSplit(test_size=0.2, random_state=42)` grouped by `company_name` (or company-grouped stratified sampling for multi-class seniority).
  - *Salary split result:* `33,058` train rows (`5,877` companies) vs. `10,959` held-out test rows (`1,470` **completely unseen** companies — `0` company overlap).
  - *Seniority split result:* `45,927` train rows (`8,293` companies) vs. `11,483` held-out test rows (`2,073` unseen companies).
- **Cross-Validation (CV):** Uses **5-fold `GroupKFold`** (salary) and **4-fold `StratifiedGroupKFold`** (seniority) strictly inside the training split, keeping the `20%` held-out test set completely untouched until final evaluation.

---

## 2. Four Explicit Anti-Leakage Protections

| Threat | What Could Go Wrong | How This Project Blocks It |
|---|---|---|
| **Employer Memorization** | Duplicate role templates split across train & test inflate accuracy | Grouped splits by `company_name` (`0` company overlap across splits) |
| **Preprocessing Leakage** | Fitting TF-IDF vocabulary or `StandardScaler` on train+test leaks word IDF & test mean/variance | All transformers fit **inside** `sklearn.pipeline.Pipeline` during each CV fold |
| **Target Leakage in Text** | Strings like `"$140k - $160k"` or `"$45/hr"` remain in `title` or `job_description` | `scrub_salary_leakage()` redacts dollar figures & pay phrases before vectorization |
| **Target Proxy (`pay_basis`)** | In live inference (`/predict`), users don't know if a future role is salaried or hourly | Main salary model **excludes** `pay_basis` (`salary_rate_unit`); we measure its exact lift in a controlled ablation only |

---

## 3. Feature Architecture (`features.py`)

Both training and live FastAPI inference pass inputs through [`src/job_intel/ml/features.py`](../src/job_intel/ml/features.py) so **feature schema, missing-value imputation, and text formatting never skew between offline training and online serving**.

```mermaid
flowchart LR
  accTitle: Unified Training and Inference Sparse Feature Pipeline
  accDescr: Shows raw fields or API JSON transformed via prepare_inference_frame and ColumnTransformer into one concatenated sparse matrix for Ridge or LightGBM.
  IN["Raw Posting or API Request"] -->|"build_feature_dataframe() / prepare_inference_frame()"| DF["Standardized Feature Columns"]
  DF -->|"title_clean (scrubbed)"| T1["TF-IDF (1-2 ngrams, max 2,500)"]
  DF -->|"skills_text (canonical)"| T2["TF-IDF (1-2 ngrams, max 2,000)"]
  DF -->|"body_text_scrubbed (max 2,500 chars)"| T3["TF-IDF (1-2 ngrams + stop_words, max 3,500)"]
  DF -->|"Categoricals (work_model, country, state, ats...)"| T4["SimpleImputer + OneHotEncoder (min_frequency=10)"]
  DF -->|"Numerics (skills_count, desc_word_count, travel...)"| T5["SimpleImputer(median) + StandardScaler(with_mean=False)"]
  T1 --> MAT["Concatenated Sparse Matrix (CSR)"]
  T2 --> MAT
  T3 --> MAT
  T4 --> MAT
  T5 --> MAT
```

### Why Multi-Field TF-IDF Instead of One Giant Bag-of-Words?
A job title (`"Data Scientist"`), a skills tag (`"PyTorch"`, `"SQL"`), and a 400-word company boilerplate paragraph have very different signal-to-noise ratios. Separating them into three dedicated `TfidfVectorizer` blocks lets linear models weight title/skill tokens strongly without getting drowned out by long descriptions, while `max_features` caps (`2,500` / `2,000` / `3,500`) keep total matrix width lean (~`7,593` active salary features after OHE `min_frequency=10`) and prevent memory bloat.

---

## 4. Important Code Elements in `features.py`

### 1. Parity Between Training & Live Inference
- `build_feature_dataframe(df, scrub_salary=True, mask_title_keywords=False)` — Transforms cleaned Parquet rows during training/benchmarking, concatenating `title`, `skills_text`, `minimum_qualifications`, `responsibilities`, and `job_description` (`desc_cap=2500` characters) with optional leakage scrubbing or title-keyword masking.
- `prepare_inference_frame(...)` — Converts a single API payload (`title`, `skills`, `description`, `work_model`, `job_level`, `us_state`, etc.) into a 1-row `DataFrame` matching the **exact** column names and defaults (`skills_text` joined by ` | `) expected by `salary_pipeline.joblib` and `level_pipeline.joblib`.
- **Why it matters:** A classic deployment bug ("training-serving skew") occurs when offline training cleans/joins text one way and the API builds inputs differently. Sharing these helpers eliminates that class of bug.

### 2. Sparse Column Transformer (`build_sparse_preprocessor`)

```python
preprocessor = build_sparse_preprocessor(
    cat_cols=SALARY_CAT_COLS_NO_BASIS,
    num_cols=SALARY_NUM_COLS,
    max_body_features=3500,
)
```
- **What it does:** Builds a `ColumnTransformer` combining three `TfidfVectorizer` channels (`sublinear_tf=True`), categorical encoding (`OneHotEncoder(handle_unknown="ignore", min_frequency=10)`), and numeric scaling (`SimpleImputer(strategy="median")` + `StandardScaler(with_mean=False)`).
- **Why key parameters matter:**
  - `sublinear_tf=True` (`1 + log(tf)`): Prevents a single keyword repeated 8 times in a verbose posting from overpowering normal postings.
  - `min_frequency=10` & `handle_unknown="ignore"`: Pools rare states/ATS labels into an `"infrequent"` bucket so unseen API inputs never throw an unknown-category error.
  - `with_mean=False`: Preserves CSR sparse efficiency (mean-centering would turn sparse zeroes dense and explode memory).

### 3. Training & Scoring Helper (`build_numeric_target_metrics`)
- **What it does:** Computes **RMSLE**, **R² (in log space)**, **MAE ($)**, **MdAE ($)**, and **Within ±20%** (percentage of predictions within `[0.80 * actual, 1.20 * actual]`) after inverting predictions back to USD.
- **Why multiple metrics matter:** A `$30k` error on a `$300k` physician role (`10%` error) is minor compared to a `$30k` error on a `$40k` retail job (`75%` error). Evaluating both proportional metrics (`RMSLE`, `Within ±20%`) and dollar metrics (`MAE`, `MdAE`) exposes performance fairly across hourly and executive tiers.

---

**Next:** [04 — ML Models & Benchmarks](./04_ml_models_and_benchmarks.md)

