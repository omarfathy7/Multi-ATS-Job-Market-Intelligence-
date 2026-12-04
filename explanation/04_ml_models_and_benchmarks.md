# 04 — Supervised ML Models & Benchmarks

This guide covers the platform's two supervised prediction tasks—**Annualized USD Salary Regression** ([`salary.py`](../src/job_intel/ml/salary.py)) and **5-Tier Seniority Classification** ([`seniority.py`](../src/job_intel/ml/seniority.py))—plus how systematic cross-validation in [`benchmark.py`](../src/job_intel/ml/benchmark.py) selected each production model.

---

## 1. Part A: Annualized USD Salary Regression (`salary.py`)

### Modeling Framing & Target Transformation

- **Dataset Scope:** `44,017` clean annualizable USD rows (`7,347` companies):
  - **Train Split:** `33,058` postings across `5,877` companies (`4`-/`5`-fold `GroupKFold` for tuning/selection).
  - **Untouched Held-Out Test Split:** `10,959` postings across `1,470` **unseen** companies.
- **Target Variable:** `annual_usd_clean` spans `$15,000` to `$1,000,000` (`median = $57,000`), creating strong positive right skew.
- **Why Predict in Log Space (`np.log1p` / `np.expm1`)?**
  In compensation data, a `$15,000` error on a `$40,000` role is huge (`37.5%`), while a `$15,000` error on a `$250,000` physician posting is small (`6%`). Wrapping every regression pipeline inside scikit-learn's `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` makes ordinary least-squares/gradient steps optimize proportional accuracy (**RMSLE**), stabilizes variance across hourly and salaried regimes, and ensures predictions never drop below zero.

### Important Code Elements (`salary.py`)

```python
pipeline = Pipeline([("prep", preprocessor), ("reg", estimator)])
model = TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)
model.fit(X_train, y_train)
```
- **What it does:** Fits the sparse text/categorical/numeric preprocessor **strictly on `X_train`**, fits `reg` against `log(1 + y_train)`, and automatically applies `exp(pred) - 1` whenever `.predict(X)` is called.
- **Why it is needed:** Keeps target scaling coupled cleanly inside one saved `joblib` artifact (`salary_pipeline.joblib`), preventing manual inverse-transform mistakes at inference time.

```python
pred = predict_salary(
    bundle,
    title="Senior Data Analyst",
    skills=["Python", "SQL"],
    description="Build data pipelines",
    work_model="Remote",
    job_level="Senior",
    us_state="TX",
)
```
- **What it does:** Calls `prepare_inference_frame()`, predicts USD pay, and computes an empirical **80% prediction interval** (`interval_80_low_usd` to `interval_80_high_usd`) using the held-out residual standard deviation (`residual_log_std = 0.2745`, scaled by normal `z = ±1.2816` in log space and clipped to `[$15,000, $1,000,000]`).
- **Why it is needed:** Salary depends on uncaptured factors (company size, exact equity, negotiation). Showing an 80% uncertainty band communicates honest precision instead of false certainty.

### 5-Fold `GroupKFold` CV Benchmark (No `pay_basis`, `$`-Scrubbed)

| Model | CV RMSLE (`Mean ± Std`) | R² log (`Mean ± Std`) | MAE USD (`Mean ± Std`) | MdAE USD | Within ±20% | Fit Time | Complexity |
|---|---:|---:|---:|---:|---:|---:|---|
| **`ridge`** (**Winner**) | **`0.2688 ± 0.0123`** | **`0.7741 ± 0.0191`** | **`$16,611 ± $933`** | `$9,242` | `61.13%` | `12.23s` | `Ridge` (`7,593` weights) |
| `lightgbm` | `0.2750 ± 0.0124` | `0.7635 ± 0.0220` | `$16,863 ± $941` | **`$9,209`** | **`61.40%`** | `22.96s` | `LGBMRegressor` (`200` trees) |
| `elasticnet` | `0.2799 ± 0.0132` | `0.7551 ± 0.0210` | `$17,472 ± $1,082` | `$9,581` | `58.98%` | `18.92s` | `ElasticNet` (`944 / 7,593` non-zero) |
| `extratrees` | `0.3040 ± 0.0125` | `0.7107 ± 0.0271` | `$18,770 ± $1,072` | `$10,191` | `56.15%` | `54.82s` | `ExtraTreesRegressor` (`60` trees) |
| `dummy_median` | `0.5844 ± 0.0150` | `-0.0665 ± 0.0445` | `$36,551 ± $1,605` | `$20,162` | `22.88%` | `12.13s` | `DummyRegressor` baseline |

### Why Did Linear `Ridge` Beat `LightGBM` & `ExtraTrees`?
Tree models split one sparse feature at a time, which struggles when predictive signal is spread across thousands of additive TF-IDF n-grams (`7,593` active columns) and struggles to combine extreme log-salary additions smoothly. L2-regularized `Ridge` aggregates small weights across every title word, skill tag, state, and duty phrase simultaneously—cutting training time nearly in half (`12.23s` vs `22.96s`) while achieving the best CV `RMSLE` (`0.2688`) and `R²` (`0.7741`).

Top learned Ridge drivers in [`models/registry.json`](../models/registry.json) align cleanly with domain intuition: `title:dentist` (`0.9867`), `title:physician` (`0.8543`), `title:data entry` (`0.6837`), `body:store` (`0.6342`), `body:leads` (`0.6054`), `body:years` (`0.5781`), `body:10 years` (`0.4964`), `title:veterinarian` (`0.4622`).

### Held-Out Test Performance & `pay_basis` Ablation
- **Untouched Held-Out Test (`ridge`, `10,959` rows):** `RMSLE = 0.2753`, `R²(log) = 0.7623`, `MAE = $17,370.86`, `MdAE = $8,821.12`, `Within ±20% = 62.16%`, `residual_log_std = 0.2745`.
- **Stratified Test Breakdown:**
  - `hourly` subset (`7,161` rows): `RMSLE = 0.2568`, `R²(log) = 0.6158`, `MAE = $11,574.55`, `MdAE = $6,562.32`, `Within ±20% = 65.88%`.
  - `yearly` subset (`3,798` rows): `RMSLE = 0.3072`, `R²(log) = 0.5793`, `MAE = $28,299.61`, `MdAE = $17,596.09`, `Within ±20% = 55.13%`.
- **Ablation With `pay_basis` Included:** Adding raw `salary_rate_unit` (`hourly` vs `yearly`) improves held-out benchmark `RMSLE` slightly from `0.2753` to **`0.2732`** (`R² = 0.7660`, `Within ±20% = 62.72%`; `train_models.py` standalone fit achieved `0.2724` / `R² = 0.7673`). We keep `pay_basis` **excluded** from the production predictor so API users don't have to guess whether an employer internally logs a job as hourly or salaried.

---

## 2. Part B: 5-Tier Seniority Classification (`seniority.py`)

### Why Macro-F1 and Class Balancing Matter Here
The `57,410` postings with explicit `job_level_clean` labels are strongly imbalanced:
- `Mid`: `33,717` (`58.7%`)
- `Entry`: `14,594` (`25.4%`)
- `Senior`: `7,284` (`12.7%`)
- `Intern`: `1,029` (`1.8%`)
- `Leadership`: `786` (`1.4%`)

A dummy classifier predicting `"Mid"` for every job scores ~59% raw accuracy while failing completely on `Intern`, `Senior`, and `Leadership` (`Macro-F1 = 0.1480`). Therefore, we train with `class_weight="balanced"` and select by **Macro-F1** and **Balanced Accuracy** using **4-fold `StratifiedGroupKFold`** (`45,927` train rows across `8,293` companies / `11,483` untouched test rows across `2,073` unseen companies).

### 4-Fold `StratifiedGroupKFold` CV Benchmark

| Model | Macro-F1 (`Mean ± Std`) | Balanced Acc (`Mean ± Std`) | Weighted-F1 (`Mean ± Std`) | Fit Time | Complexity |
|---|---:|---:|---:|---:|---|
| **`lightgbm_balanced`** (**Winner**) | **`0.6928 ± 0.0097`** | **`0.7457 ± 0.0164`** | **`0.7115 ± 0.0074`** | `61.27s` | `LGBMClassifier` (`160` trees) |
| `logistic_balanced` | `0.6671 ± 0.0052` | `0.7431 ± 0.0058` | `0.6923 ± 0.0126` | `54.52s` | `LogisticRegression` (`38,095` params) |
| `extratrees_balanced` | `0.6563 ± 0.0109` | `0.7356 ± 0.0072` | `0.6699 ± 0.0037` | `57.12s` | `ExtraTreesClassifier` (`60` trees) |
| `linear_svc_direct` | `0.6518 ± 0.0022` | `0.6719 ± 0.0068` | `0.6967 ± 0.0129` | `29.41s` | `LinearSVC` (`38,095` params) |
| `linear_svc_calibrated` | `0.5852 ± 0.0137` | `0.5282 ± 0.0171` | `0.6695 ± 0.0076` | `53.68s` | `CalibratedClassifierCV` |
| `dummy_majority` | `0.1480 ± 0.0000` | `0.2000 ± 0.0000` | `0.4346 ± 0.0000` | `15.91s` | `DummyClassifier` baseline |

### Why Did `lightgbm_balanced` Beat Linear Models Here?
Unlike salary (which sums thousands of keyword premiums smoothly), seniority depends on **non-linear interactions** across `years`, scope verbs (`"mentor"`, `"budget"`, `"strategy"`), skill combinations, and work/ATS context. Gradient-boosted trees capture those decision boundaries natively while outputting well-calibrated `predict_proba()` scores used directly by `/api/v1/predict/level`.

### Held-Out Test Breakdown & Title-Masking Ablation
- **Untouched Held-Out Test (`lightgbm_balanced`, `11,483` rows):** **`Macro-F1 = 0.7197`**, **`Balanced Accuracy = 0.7858`**, **`Weighted-F1 = 0.7137`**.
  - `Intern` (`n=206`): Precision `0.8400`, Recall `0.9175`, **F1 `0.8770`**
  - `Entry` (`n=2,919`): Precision `0.5959`, Recall `0.8195`, **F1 `0.6900`**
  - `Mid` (`n=6,744`): Precision `0.8509`, Recall `0.6398`, **F1 `0.7304`**
  - `Senior` (`n=1,457`): Precision `0.5850`, Recall `0.7817`, **F1 `0.6692`**
  - `Leadership` (`n=157`): Precision `0.5354`, Recall `0.7707`, **F1 `0.6319`**
- **Title-Keyword Masking Ablation:** When explicit seniority words (`senior`, `intern`, `director`, `principal`, etc.) are replaced with `[LEVEL_MASKED]`, held-out test scores drop only from `0.7197` to **`Macro-F1 = 0.6532`** (`Balanced Acc = 0.7000`, `Weighted-F1 = 0.6951`). This confirms the classifier understands job responsibilities and skill expectations rather than acting as a brittle keyword lookup table.

### Key Inference Call (`predict_seniority` in `seniority.py`)

```python
sen_pred = predict_seniority(
    sen_bundle,
    title="Senior Analyst",
    skills=["Python", "SQL"],
    description="Lead quantitative projects",
)
# Returns {"predicted_level": ..., "probabilities": {tier: prob, ...}, "model_name": ...}
```
- **What it does:** Formats inputs via `prepare_inference_frame()`, calls `pipeline.predict_proba(frame)[0]`, sorts class probabilities descending, and returns both the top class and full probability distribution for bar-chart visualization on `/predict`.

---

**Next:** [05 — Job Retrieval & Skills Intelligence](./05_retrieval_and_skills_intelligence.md)

