# Machine Learning, Retrieval & Clustering Evaluation Report

Generated programmatically from [final_benchmark.json](../models/final_benchmark.json) and [registry.json](../models/registry.json).
- **Dataset:** `NextGig-Rocks/global-job-postings-multi-ats` (`CC BY 4.0`, pinned revision `fc9787e07b2a9b5f11a470c503c36e854abd6378`)
- **Trained / Evaluated Timestamp (UTC):** `2026-12-04T11:41:39.935860+00:00`

## Executive Benchmark Summary (CV-Driven Selection & Untouched Test Evaluation)

| Task | Previous Baseline | Benchmark Winner (Strict CV Selection) | Primary CV Score (Mean ± Std) | Untouched Held-Out Test Score | Change? |
|---|---|---|---|---|---|
| Salary Regression | `ridge` | **`ridge`** | RMSLE `0.2688 ± 0.0123`, R² `0.7741` | RMSLE `0.2753`, R² `0.7623`, MdAE `$8,821` | Confirmed optimal |
| Seniority Classification | `lightgbm_balanced` | **`lightgbm_balanced`** | Macro-F1 `0.6928 ± 0.0097`, BalAcc `0.7457` | Macro-F1 `0.7197`, BalAcc `0.7858` | Confirmed optimal |
| Job Retrieval | `hybrid_w221_lsa_a55` | **`tfidf_uniform`** | MRR@10 `0.6897 ± 0.0981`, Recall@10 `0.8500` | MRR@10 `0.7336`, Recall@10 `0.8900`, nDCG@10 `0.7565` | **Replaced** (`alpha=1.0`, uniform weights) |
| Skills Clustering | `minibatch_kmeans_k14` | **`kmeans_k19`** | Cosine Silhouette `0.3190 ± 0.0055`, CH `300.1` | Cosine Silhouette `0.3349`, CH `501.7` | **Replaced** (`KMeans`, `k=19`) |

---

## 1. Annualized USD Salary Regression
- **Split & Protocol:** `GroupShuffleSplit(80/20) + 5-fold GroupKFold on company_name` — `33,058` train rows (`5,877` companies) / `10,959` untouched held-out test rows (`1,470` unseen companies), totaling **`44,017` authoritative clean USD rows** (reconciled from initial exploratory estimate of `44,055` after rejecting `38` half-zero/inverted `salary_min/salary_max` pairs in [data_audit_report.md](data_audit_report.md)). Selection criterion: `lowest 5-fold CV mean RMSLE`.
- **Leakage Guards:** Target transform (`log1p` / `expm1`), TF-IDF, SVD, scalers, and encoders fit strictly inside each CV training fold; `$` and pay-rate strings scrubbed before feature extraction; `pay_basis` excluded from main feature set.

| Model | RMSLE (Mean ± Std) | R² log (Mean ± Std) | MAE USD (Mean ± Std) | MdAE USD | Within 20% | Fit (s) | Pred (s) | Complexity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `dummy_median` | 0.5844 ± 0.0150 | -0.0665 ± 0.0445 | $36,551 ± $1,605 | $20,162 | 22.88% | 12.13 | 1.76 | DummyRegressor |
| **`ridge`** | 0.2688 ± 0.0123 | 0.7741 ± 0.0191 | $16,611 ± $933 | $9,242 | 61.13% | 12.23 | 1.93 | Ridge (7,593 / 7,593 non-zero weights) |
| `elasticnet` | 0.2799 ± 0.0132 | 0.7551 ± 0.0210 | $17,472 ± $1,082 | $9,581 | 58.98% | 18.92 | 1.70 | ElasticNet (944 / 7,593 non-zero weights) |
| `lightgbm` | 0.2750 ± 0.0124 | 0.7635 ± 0.0220 | $16,863 ± $941 | $9,209 | 61.40% | 22.96 | 1.99 | LGBMRegressor (200 trees) |
| `extratrees` | 0.3040 ± 0.0125 | 0.7107 ± 0.0271 | $18,770 ± $1,072 | $10,191 | 56.15% | 54.82 | 1.77 | ExtraTreesRegressor (60 trees) |

- **Untouched Held-Out Test (`ridge`, fit 16.23s):** RMSLE = `0.2753`, R²(log) = `0.7623`, MAE = `$17,370.86`, MdAE = `$8,821.12`, Within ±20% = `62.16%`, residual log std = `0.2745`.
- **Stratified Test Breakdown:** Hourly (`n=7,161`): RMSLE = `0.2568`, MdAE = `$6,562`, Within-20% = `65.88%` | Yearly (`n=3,798`): RMSLE = `0.3072`, MdAE = `$17,596`, Within-20% = `55.13%`.
- **Required Ablation (with `pay_basis`):** RMSLE = `0.2732`, R²(log) = `0.7660`, MAE = `$17,294.98`, Within-20% = `62.72%` (confirming only a `0.0021` RMSLE delta without exposing `pay_basis`).
- **Justification for `ridge`:** High-dimensional sparse lexical features (`7,593` total weights across role title TF-IDF n-grams, body bigrams, skills, and categoricals) exhibit largely additive log-salary structure. L2-regularized `ridge` achieves the lowest CV RMSLE (`0.2688 ± 0.0123`) and highest R² (`0.7741 ± 0.0191`) in the fastest fit time (`12.23s`), outperforming `lightgbm` (`0.2750`, `22.96s`), `elasticnet` (`0.2799`, `18.92s`, where L1 pruning to `944` non-zero weights drops subtle long-tail title signals), and `extratrees` (`0.3040`, `54.82s`).

---

## 2. Seniority / Job-Level Classification
- **Split & Protocol:** `StratifiedGroupKFold(5) 80/20 + 4-fold inner StratifiedGroupKFold on company_name` — `45,927` train rows (`8,293` companies) / `11,483` untouched held-out test rows (`2,073` unseen companies). Selection criterion: `highest 4-fold CV mean Macro-F1`.

| Model | Macro-F1 (Mean ± Std) | Bal Acc (Mean ± Std) | Weighted-F1 (Mean ± Std) | Fit (s) | Pred (s) | Complexity |
|---|---:|---:|---:|---:|---:|---|
| `dummy_majority` | 0.1480 ± 0.0000 | 0.2000 ± 0.0000 | 0.4346 ± 0.0000 | 15.91 | 3.07 | DummyClassifier |
| `logistic_balanced` | 0.6671 ± 0.0052 | 0.7431 ± 0.0058 | 0.6923 ± 0.0126 | 54.52 | 4.19 | LogisticRegression (38,095 / 38,095 non-zero weights) |
| `linear_svc_direct` | 0.6518 ± 0.0022 | 0.6719 ± 0.0068 | 0.6967 ± 0.0129 | 29.41 | 3.22 | LinearSVC (38,095 / 38,095 non-zero weights) |
| `linear_svc_calibrated` | 0.5852 ± 0.0137 | 0.5282 ± 0.0171 | 0.6695 ± 0.0076 | 53.68 | 3.72 | CalibratedClassifierCV |
| **`lightgbm_balanced`** | 0.6928 ± 0.0097 | 0.7457 ± 0.0164 | 0.7115 ± 0.0074 | 61.27 | 4.86 | LGBMClassifier (160 trees) |
| `extratrees_balanced` | 0.6563 ± 0.0109 | 0.7356 ± 0.0072 | 0.6699 ± 0.0037 | 57.12 | 3.99 | ExtraTreesClassifier (60 trees) |

- **Untouched Held-Out Test (`lightgbm_balanced`, fit 67.06s):** Macro-F1 = `0.7197`, Weighted-F1 = `0.7137`, Balanced Accuracy = `0.7858`.
- **Required Ablation (Title Seniority Keywords Masked):** Macro-F1 = `0.6532`, Weighted-F1 = `0.6951`, Balanced Accuracy = `0.7000` (`0.0665` Macro-F1 gap demonstrates substantial residual predictive signal in descriptions, skills, and ATS metadata).

| Class (Held-Out Test) | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `Intern` | 0.8400 | 0.9175 | 0.8770 | 206 |
| `Entry` | 0.5959 | 0.8195 | 0.6900 | 2,919 |
| `Mid` | 0.8509 | 0.6398 | 0.7304 | 6,744 |
| `Senior` | 0.5850 | 0.7817 | 0.6692 | 1,457 |
| `Leadership` | 0.5354 | 0.7707 | 0.6319 | 157 |

- **Justification for `lightgbm_balanced`:** Non-linear tree boosting with balanced class weights captures interactions across `title` bigrams, dense `SVD-48` JD context, `skills_count`, and `ats_name` (`Macro-F1 = 0.6928 ± 0.0097`), beating second-best `logistic_balanced` (`0.6671 ± 0.0052`) by `+0.0257` Macro-F1, `extratrees_balanced` (`0.6563`), `linear_svc_direct` (`0.6518`), and `linear_svc_calibrated` (`0.5852`, where sigmoid calibration attenuates rare-class recall for `Intern`/`Leadership`).

---

## 3. Job Retrieval (Title-Masked Role Matching)
- **Split & Protocol:** `Disjoint 400 dev queries (5 folds x 80) + 400 untouched held-out test queries (title masked)` across `112,816` job postings. Selection criterion: `highest 5-fold dev CV mean MRR@10`.
- **Index Footprint:** Sparse TF-IDF CSR matrix (`12k` vocab) = `63.47 MB`; Dense LSA-64 float32 matrix = `27.54 MB`.

| Method | MRR@10 (Mean ± Std) | Recall@10 (Mean ± Std) | nDCG@10 (Mean ± Std) | Latency (ms/q) |
|---|---:|---:|---:|---:|
| **`tfidf_uniform`** | 0.6897 ± 0.0981 | 0.8500 ± 0.0805 | 0.7119 ± 0.0938 | 58.91 |
| `tfidf_weighted_221` | 0.6834 ± 0.1002 | 0.8550 ± 0.0622 | 0.7077 ± 0.0850 | 58.61 |
| `tfidf_weighted_131` | 0.6544 ± 0.0967 | 0.8350 ± 0.0899 | 0.6850 ± 0.0943 | 63.16 |
| `tfidf_field_split_55_45` | 0.5979 ± 0.0642 | 0.7750 ± 0.0786 | 0.6263 ± 0.0750 | 71.96 |
| `lsa_64_dense` | 0.5184 ± 0.0570 | 0.7425 ± 0.0629 | 0.5628 ± 0.0613 | 5.13 |
| `hybrid_w221_lsa_a55` | 0.6806 ± 0.0897 | 0.8475 ± 0.0709 | 0.7023 ± 0.0807 | 63.74 |
| `hybrid_w221_lsa_a80` | 0.6806 ± 0.1046 | 0.8450 ± 0.0710 | 0.7034 ± 0.0880 | 63.74 |
| `hybrid_w131_lsa_a85` | 0.6595 ± 0.0912 | 0.8350 ± 0.0826 | 0.6851 ± 0.0883 | 68.56 |
| `bm25_default_k15_b75` | 0.6351 ± 0.0907 | 0.8050 ± 0.0950 | 0.6581 ± 0.0929 | 81.27 |
| `bm25_tuned_w_k12_b40` | 0.6343 ± 0.0793 | 0.8000 ± 0.0679 | 0.6567 ± 0.0796 | 88.51 |
| `bm25_tuned_w_k09_b25` | 0.6273 ± 0.0767 | 0.7925 ± 0.0682 | 0.6518 ± 0.0779 | 80.11 |

**Untouched Held-Out Test Comparison (400 disjoint title-masked queries):**

| Configuration | MRR@10 | Recall@10 | nDCG@10 | Latency (ms/q) |
|---|---:|---:|---:|---:|
| **`tfidf_uniform`** | 0.7336 ± 0.0363 | 0.8900 ± 0.0137 | 0.7565 ± 0.0242 | 40.54 |
| `hybrid_w221_lsa_a55` | 0.7396 ± 0.0310 | 0.8775 ± 0.0105 | 0.7525 ± 0.0227 | 44.00 |
| `tfidf_weighted_221` | 0.7532 ± 0.0410 | 0.8850 ± 0.0240 | 0.7635 ± 0.0294 | 40.17 |

- **Justification for Replacing Previous Hybrid (`alpha=0.55`) with `tfidf_uniform` (`alpha=1.0`):** Strict dev-CV selected `tfidf_uniform` (`MRR@10 = 0.6897 ± 0.0981`). Heavy `0.45` LSA blending (`hybrid_w221_lsa_a55`) compresses 12k exact skill/role tokens into 64 dense dimensions, hurting specificity (`lsa_64_dense` alone drops to `0.5184` MRR@10) and reducing held-out `Recall@10` (`0.8775` vs `0.8900`) and `nDCG@10` (`0.7525` vs `0.7565`), while adding query-time projection latency (`44.00 ms` vs `40.54 ms`). All BM25Okapi variants (`0.6273–0.6351` MRR@10) underperformed TF-IDF sublinear cosine weighting and were slower (`80.1–88.5 ms/q`). Promoting `tfidf_uniform` sets `default_alpha = 1.0` in `HybridSearchEngine` while keeping LSA matrices for optional semantic blending (`alpha < 1.0`). Note that `tfidf_weighted_221` achieved a higher held-out test point estimate (`0.7532` vs `0.7336` MRR@10), well within fold variance, but strict CV governed selection before touching the test set.

---

## 4. Skills Profile Clustering
- **Split & Protocol:** `80/20 dev/test split; 5-fold CV on dev (64,176 rows), untouched held-out test (16,044 rows)`. Selection criterion: `highest 5-fold CV mean cosine Silhouette score among full-corpus-feasible methods`.
- **Hardware & Complexity Boundary:** Full N=80,220 Agglomerative requires ~25.8 GB RAM for pairwise distances (> 5.07 GB available); evaluated fairly on identical 5,000-row validation slices.

| Algorithm & k | Cosine Silhouette (Mean ± Std) | Calinski-Harabasz | Fit (s) | Full-Corpus Feasible? |
|---|---:|---:|---:|:---:|
| `minibatch_kmeans_k8` | 0.2343 ± 0.0177 | 322.4 | 0.25 | Yes |
| `kmeans_k8` | 0.2460 ± 0.0069 | 341.2 | 0.65 | Yes |
| `agglomerative_ward_5k_k8` | 0.1389 ± 0.0091 | 241.4 | 1.36 | No (5k slice) |
| `minibatch_kmeans_k10` | 0.2353 ± 0.0215 | 293.4 | 0.22 | Yes |
| `kmeans_k10` | 0.2562 ± 0.0170 | 320.4 | 0.96 | Yes |
| `agglomerative_ward_5k_k10` | 0.1568 ± 0.0180 | 235.6 | 1.37 | No (5k slice) |
| `minibatch_kmeans_k12` | 0.2424 ± 0.0172 | 282.5 | 0.31 | Yes |
| `kmeans_k12` | 0.2825 ± 0.0137 | 312.8 | 0.95 | Yes |
| `agglomerative_ward_5k_k12` | 0.1641 ± 0.0155 | 233.4 | 1.36 | No (5k slice) |
| `minibatch_kmeans_k14` | 0.2799 ± 0.0102 | 296.6 | 0.22 | Yes |
| `kmeans_k14` | 0.2944 ± 0.0101 | 303.8 | 1.10 | Yes |
| `agglomerative_ward_5k_k14` | 0.1927 ± 0.0134 | 234.6 | 1.50 | No (5k slice) |
| `minibatch_kmeans_k16` | 0.2861 ± 0.0074 | 279.7 | 0.25 | Yes |
| `kmeans_k16` | 0.3002 ± 0.0125 | 294.6 | 1.33 | Yes |
| `agglomerative_ward_5k_k16` | 0.1926 ± 0.0122 | 230.4 | 1.08 | No (5k slice) |

- **Initial Grid Result (`k=8..16`):** Exact full-batch `KMeans` beat `MiniBatchKMeans` at every tested `k` in `0.65s–1.33s`, outperforming `minibatch_kmeans_k14` (`0.2799 ± 0.0102`) and reaching `0.3002 ± 0.0125` at `k=16` (whereas `AgglomerativeClustering(ward)` on `5,000`-row slices achieved `0.1389–0.1927` and is RAM-infeasible at `N=80,220`). Because `k=16` hit the right grid boundary while Calinski-Harabasz declined from `k=8` to `k=16`, a focused dev-only sweep across `k=12..24` was run before finalizing `k`.

### 4.1 Focused Follow-Up Benchmark (`k = 12..24` on Dev Split; Multi-Criterion Selection)
- **Protocol:** `Dev-only 5-fold CV on 64,176 rows (paired 5,000-row validation slices); 16,044-row test set UNTOUCHED` — metrics evaluated: 5-fold CV Cosine Silhouette, Calinski-Harabasz, dev inertia, cluster size distribution, and skill-domain interpretability.

| `k` | Cosine Silhouette (Mean ± Std) | Calinski-Harabasz (Mean ± Std) | Dev Inertia | Min–Max Cluster Share | Size CV | Clusters `<2%` | Top-1 Skill Share |
|---:|---:|---:|---:|---|---:|---:|---:|
| `12` | 0.2790 ± 0.0106 | 311.0 ± 5.8 | 34,366 | 3.53% – 15.97% | 0.473 | 0 | 63.2% |
| `13` | 0.2853 ± 0.0146 | 307.2 ± 8.0 | 33,130 | 3.63% – 19.11% | 0.579 | 0 | 67.2% |
| `14` | 0.2956 ± 0.0055 | 305.1 ± 4.6 | 31,932 | 3.99% – 17.02% | 0.451 | 0 | 69.6% |
| `15` | 0.3010 ± 0.0110 | 302.7 ± 6.9 | 31,028 | 3.24% – 14.82% | 0.438 | 0 | 66.3% |
| `16` | 0.2994 ± 0.0094 | 294.6 ± 4.0 | 29,833 | 3.63% – 13.02% | 0.400 | 0 | 69.9% |
| `17` | 0.3122 ± 0.0064 | 304.0 ± 5.5 | 29,111 | 3.31% – 13.80% | 0.428 | 0 | 70.7% |
| `18` | 0.3074 ± 0.0113 | 294.4 ± 8.7 | 28,327 | 3.05% – 11.85% | 0.413 | 0 | 69.3% |
| **`19`** | 0.3190 ± 0.0055 | 300.1 ± 4.1 | 27,123 | 3.29% – 11.13% | 0.421 | 0 | 71.2% |
| `20` | 0.3189 ± 0.0119 | 295.5 ± 11.1 | 27,087 | 2.93% – 9.08% | 0.380 | 0 | 70.7% |
| `21` | 0.3318 ± 0.0050 | 296.1 ± 2.3 | 26,126 | 2.76% – 9.16% | 0.352 | 0 | 71.6% |
| `22` | 0.3313 ± 0.0100 | 293.6 ± 6.6 | 25,587 | 2.98% – 9.36% | 0.342 | 0 | 75.5% |
| `23` | 0.3398 ± 0.0070 | 291.0 ± 5.2 | 25,075 | 0.99% – 9.05% | 0.414 | 1 | 72.4% |
| `24` | 0.3400 ± 0.0065 | 290.6 ± 6.2 | 24,782 | 2.58% – 6.08% | 0.267 | 0 | 72.1% |

- **Promoted Untouched Held-Out Test (`kmeans_k19`, n=8,000 sample):** Cosine Silhouette = **`0.3349`**, Calinski-Harabasz = **`501.7`** (beating prior `k=16` held-out test scores of `0.3128` Silhouette and `495.0` CH on the exact same test slice).
- **Why Highest Silhouette (`k=23`, `k=24`) Was Rejected:** Silhouette plateaus between `k=23` (`0.3398`) and `k=24` (`0.3400`), Calinski-Harabasz falls to sweep lows (`291.0` / `290.6`), `k=23` spawns a `0.99%` micro-cluster, and `k=22..24` split generic `Customer Service / Communication` roles into `6–7` overlapping soft-skill pockets.
- **Justification for Promoting `kmeans_k19` (`k=17` Compact Alternative):** `k=19` pairs strong CV stability (`0.3190 ± 0.0055`) with a local Calinski-Harabasz rebound (`300.1 ± 4.1`, exceeding `k=16`, `18`, and `20..24`), the sharpest inertia elbow (`-1,204` from `k=18 → 19` vs `-35.8` to `k=20`), well-balanced clusters (`3.29%–11.13%`, `0` small clusters), and clean separation across `Python/SQL/Power BI`, `CI/CD/Java/Kubernetes`, `Excel/Reporting`, clinical nursing vs. care support, and stakeholder management (`k=17` offers a slightly higher-CH compact alternative at `304.0` with `0.3122` Silhouette).
