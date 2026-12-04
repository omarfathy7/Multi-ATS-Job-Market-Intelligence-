"""Comprehensive leakage-free Final Model Benchmark across Salary, Seniority, Retrieval, and Clustering."""

from __future__ import annotations

import json
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from rank_bm25 import BM25Okapi
from scipy import sparse
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import AgglomerativeClustering, KMeans, MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import (
    calinski_harabasz_score,
    classification_report,
    confusion_matrix,
    silhouette_score,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedGroupKFold,
    train_test_split,
)
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

from job_intel.config import AppSettings, get_logger, get_settings
from job_intel.ml.features import build_feature_dataframe, build_numeric_target_metrics
from job_intel.ml.salary import (
    SALARY_CAT_COLS_NO_BASIS,
    SALARY_CAT_COLS_WITH_BASIS,
    SALARY_NUM_COLS,
    _extract_top_drivers,
    _make_salary_pipeline,
)
from job_intel.ml.seniority import (
    SENIORITY_CLASSES,
    _eval_cls_metrics,
    _make_seniority_pipeline,
)
from job_intel.ml.skills_and_search import _TOKEN_RE, _ndcg_at_k, _split_json_skills

logger = get_logger(__name__)


def _summarize_fold_metrics(
    fold_dicts: list[dict[str, float]],
    fit_times: list[float],
    pred_times: list[float],
    complexity: dict[str, Any],
) -> dict[str, Any]:
    keys = list(fold_dicts[0].keys())
    summary: dict[str, Any] = {
        "metrics_mean": {k: round(float(np.mean([f[k] for f in fold_dicts])), 4) for k in keys},
        "metrics_std": {
            k: round(float(np.std([f[k] for f in fold_dicts], ddof=1)), 4) for k in keys
        },
        "fit_sec_mean": round(float(np.mean(fit_times)), 2),
        "fit_sec_std": round(float(np.std(fit_times, ddof=1)), 2),
        "pred_sec_mean": round(float(np.mean(pred_times)), 3),
        "complexity": complexity,
    }
    return summary


def _model_complexity_info(fitted_estimator: Any) -> dict[str, Any]:
    est = (
        fitted_estimator.regressor_.named_steps["model"]
        if hasattr(fitted_estimator, "regressor_")
        else fitted_estimator.named_steps["clf"]
    )
    info: dict[str, Any] = {"estimator_class": type(est).__name__}
    if hasattr(est, "coef_"):
        coef = np.asarray(est.coef_)
        info["n_params_total"] = int(coef.size)
        info["n_nonzero_weights"] = int(np.sum(np.abs(coef) > 1e-8))
    elif hasattr(est, "n_estimators_"):
        info["n_trees"] = int(est.n_estimators_)
    elif hasattr(est, "n_estimators"):
        info["n_trees"] = int(est.n_estimators)
    return info


def benchmark_salary_models(
    clean_df: pd.DataFrame, settings: AppSettings
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Compare Ridge, LightGBM, ElasticNet, ExtraTrees (+ Dummy) on 5-fold GroupKFold."""
    seed = int(settings.config["ml"]["random_state"])
    test_size = float(settings.config["ml"]["test_size"])
    cv_folds = int(settings.config["ml"]["cv_folds"])

    sal_df = clean_df[clean_df["is_clean_usd_salary"]].copy().reset_index(drop=True)
    X_all = build_feature_dataframe(sal_df, mask_seniority=False)
    y_all = sal_df["annual_usd_clean"].to_numpy(dtype=np.float64)
    groups_all = sal_df["company_name"].fillna("Unknown").astype(str)
    pay_basis_all = sal_df["pay_basis_clean"].fillna("unknown").astype(str)

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(X_all, y_all, groups=groups_all))
    X_train, X_test = X_all.iloc[train_idx], X_all.iloc[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    groups_train = groups_all.iloc[train_idx]
    basis_test = pay_basis_all.iloc[test_idx]

    gkf = GroupKFold(n_splits=cv_folds)
    builders = {
        "dummy_median": lambda: _make_salary_pipeline(
            DummyRegressor(strategy="median"), SALARY_CAT_COLS_NO_BASIS
        ),
        "ridge": lambda: _make_salary_pipeline(Ridge(alpha=5.0), SALARY_CAT_COLS_NO_BASIS),
        "elasticnet": lambda: _make_salary_pipeline(
            ElasticNet(
                alpha=0.0002,
                l1_ratio=0.5,
                max_iter=2000,
                tol=1e-3,
                selection="random",
                random_state=seed,
            ),
            SALARY_CAT_COLS_NO_BASIS,
        ),
        "lightgbm": lambda: _make_salary_pipeline(
            LGBMRegressor(
                n_estimators=200,
                learning_rate=0.08,
                num_leaves=31,
                max_bin=63,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.4,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            ),
            SALARY_CAT_COLS_NO_BASIS,
        ),
        "extratrees": lambda: _make_salary_pipeline(
            ExtraTreesRegressor(
                n_estimators=60,
                max_depth=28,
                min_samples_leaf=5,
                max_features=0.15,
                random_state=seed,
                n_jobs=-1,
            ),
            SALARY_CAT_COLS_NO_BASIS,
        ),
    }

    cv_results: dict[str, Any] = {}
    for name, builder in builders.items():
        fold_metrics: list[dict[str, float]] = []
        fit_secs: list[float] = []
        pred_secs: list[float] = []
        last_comp: dict[str, Any] = {}

        for tr_i, va_i in gkf.split(X_train, y_train, groups=groups_train):
            pipe = builder()
            t0 = time.perf_counter()
            pipe.fit(X_train.iloc[tr_i], y_train[tr_i])
            fit_secs.append(time.perf_counter() - t0)

            t1 = time.perf_counter()
            preds = pipe.predict(X_train.iloc[va_i])
            pred_secs.append(time.perf_counter() - t1)

            fold_metrics.append(build_numeric_target_metrics(y_train[va_i], preds))
            last_comp = _model_complexity_info(pipe)

        cv_results[name] = _summarize_fold_metrics(fold_metrics, fit_secs, pred_secs, last_comp)
        logger.info(
            "Salary Benchmark [%s]: RMSLE=%.4f±%.4f | R2=%.4f±%.4f | fit=%.2fs",
            name,
            cv_results[name]["metrics_mean"]["rmsle"],
            cv_results[name]["metrics_std"]["rmsle"],
            cv_results[name]["metrics_mean"]["r2_log"],
            cv_results[name]["metrics_std"]["r2_log"],
            cv_results[name]["fit_sec_mean"],
        )

    winner = min(cv_results, key=lambda k: cv_results[k]["metrics_mean"]["rmsle"])
    winner_pipe = builders[winner]()
    t0 = time.perf_counter()
    winner_pipe.fit(X_train, y_train)
    final_fit_sec = round(time.perf_counter() - t0, 2)

    test_pred = np.clip(winner_pipe.predict(X_test), a_min=1.0, a_max=None)
    test_metrics = build_numeric_target_metrics(y_test, test_pred)

    stratified_test = {}
    for basis_val in ["hourly", "yearly"]:
        mask = (basis_test == basis_val).to_numpy()
        if mask.sum() > 0:
            stratified_test[basis_val] = {
                "count": int(mask.sum()),
                **build_numeric_target_metrics(y_test[mask], test_pred[mask]),
            }

    log_residuals = np.log1p(y_test) - np.log1p(test_pred)
    residual_log_std = float(np.std(log_residuals))

    # Required ablation with pay_basis on winner architecture
    ablation_est = winner_pipe.regressor_.named_steps["model"]
    ablation_pipe = _make_salary_pipeline(clone(ablation_est), SALARY_CAT_COLS_WITH_BASIS)
    ablation_pipe.fit(X_train, y_train)
    ablation_pred = np.clip(ablation_pipe.predict(X_test), a_min=1.0, a_max=None)
    ablation_metrics = build_numeric_target_metrics(y_test, ablation_pred)

    bundle = {
        "pipeline": winner_pipe,
        "residual_log_std": residual_log_std,
        "model_name": winner,
        "features": SALARY_CAT_COLS_NO_BASIS + SALARY_NUM_COLS,
    }
    report = {
        "task": "salary_regression",
        "split": f"GroupShuffleSplit(80/20) + {cv_folds}-fold GroupKFold on company_name",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_companies": int(groups_train.nunique()),
        "test_companies": int(groups_all.iloc[test_idx].nunique()),
        "selection_criterion": "lowest 5-fold CV mean RMSLE",
        "cv_results": cv_results,
        "selected_winner": winner,
        "final_fit_sec": final_fit_sec,
        "held_out_test_metrics": test_metrics,
        "stratified_test_by_pay_basis": stratified_test,
        "ablation_with_pay_basis_test": ablation_metrics,
        "residual_log_std": round(residual_log_std, 4),
        "top_drivers": _extract_top_drivers(winner_pipe, top_n=15),
    }
    return report, bundle


def benchmark_seniority_models(
    clean_df: pd.DataFrame, settings: AppSettings
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Compare LightGBM, LogisticRegression, LinearSVC (direct+calibrated), ExtraTrees (+ Dummy)."""
    seed = int(settings.config["ml"]["random_state"])
    lvl_df = clean_df[clean_df["job_level_clean"].notna()].copy().reset_index(drop=True)

    X_full = build_feature_dataframe(lvl_df, mask_seniority=False)
    X_masked = build_feature_dataframe(lvl_df, mask_seniority=True)
    y_all = lvl_df["job_level_clean"].astype(str).to_numpy()
    groups_all = lvl_df["company_name"].fillna("Unknown").astype(str)

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, test_idx = next(outer.split(X_full, y_all, groups=groups_all))
    X_train, X_test = X_full.iloc[train_idx], X_full.iloc[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    groups_train = groups_all.iloc[train_idx]

    sgkf = StratifiedGroupKFold(n_splits=4)
    builders = {
        "dummy_majority": lambda: _make_seniority_pipeline(
            DummyClassifier(strategy="most_frequent")
        ),
        "logistic_balanced": lambda: _make_seniority_pipeline(
            LogisticRegression(
                max_iter=1000, C=1.5, class_weight="balanced", solver="lbfgs", random_state=seed
            )
        ),
        "linear_svc_direct": lambda: _make_seniority_pipeline(
            LinearSVC(C=0.5, class_weight="balanced", max_iter=3000, random_state=seed)
        ),
        "linear_svc_calibrated": lambda: _make_seniority_pipeline(
            CalibratedClassifierCV(
                LinearSVC(C=0.5, class_weight="balanced", max_iter=3000, random_state=seed),
                cv=3,
                method="sigmoid",
            )
        ),
        "lightgbm_balanced": lambda: _make_seniority_pipeline(
            LGBMClassifier(
                n_estimators=160,
                learning_rate=0.08,
                num_leaves=31,
                max_bin=63,
                min_child_samples=40,
                class_weight="balanced",
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.4,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
        ),
        "extratrees_balanced": lambda: _make_seniority_pipeline(
            ExtraTreesClassifier(
                n_estimators=60,
                max_depth=28,
                min_samples_leaf=4,
                max_features=0.10,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            )
        ),
    }

    cv_results: dict[str, Any] = {}
    for name, builder in builders.items():
        fold_metrics: list[dict[str, float]] = []
        fit_secs: list[float] = []
        pred_secs: list[float] = []
        last_comp: dict[str, Any] = {}

        for tr_i, va_i in sgkf.split(X_train, y_train, groups=groups_train):
            pipe = builder()
            t0 = time.perf_counter()
            pipe.fit(X_train.iloc[tr_i], y_train[tr_i])
            fit_secs.append(time.perf_counter() - t0)

            t1 = time.perf_counter()
            preds = pipe.predict(X_train.iloc[va_i])
            pred_secs.append(time.perf_counter() - t1)

            fold_metrics.append(_eval_cls_metrics(y_train[va_i], preds))
            last_comp = _model_complexity_info(pipe)

        cv_results[name] = _summarize_fold_metrics(fold_metrics, fit_secs, pred_secs, last_comp)
        logger.info(
            "Seniority Benchmark [%s]: MacroF1=%.4f±%.4f | BalAcc=%.4f±%.4f | fit=%.2fs",
            name,
            cv_results[name]["metrics_mean"]["macro_f1"],
            cv_results[name]["metrics_std"]["macro_f1"],
            cv_results[name]["metrics_mean"]["balanced_accuracy"],
            cv_results[name]["metrics_std"]["balanced_accuracy"],
            cv_results[name]["fit_sec_mean"],
        )

    winner = max(cv_results, key=lambda k: cv_results[k]["metrics_mean"]["macro_f1"])
    winner_pipe = builders[winner]()
    t0 = time.perf_counter()
    winner_pipe.fit(X_train, y_train)
    final_fit_sec = round(time.perf_counter() - t0, 2)

    y_pred = winner_pipe.predict(X_test)
    test_metrics = _eval_cls_metrics(y_test, y_pred)
    labels_present = [c for c in SENIORITY_CLASSES if c in set(y_all)]
    cls_rep = classification_report(
        y_test, y_pred, labels=labels_present, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=labels_present).tolist()

    # Title-keyword-masking ablation on untouched held-out split
    ablation_pipe = builders[winner]()
    ablation_pipe.fit(X_masked.iloc[train_idx], y_train)
    ablation_pred = ablation_pipe.predict(X_masked.iloc[test_idx])
    ablation_metrics = _eval_cls_metrics(y_test, ablation_pred)

    bundle = {
        "pipeline": winner_pipe,
        "model_name": winner,
        "classes": list(getattr(winner_pipe, "classes_", labels_present)),
    }
    report = {
        "task": "seniority_classification",
        "split": "StratifiedGroupKFold(5) 80/20 + 4-fold inner StratifiedGroupKFold on company_name",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_companies": int(groups_train.nunique()),
        "test_companies": int(groups_all.iloc[test_idx].nunique()),
        "selection_criterion": "highest 4-fold CV mean Macro-F1",
        "cv_results": cv_results,
        "selected_winner": winner,
        "final_fit_sec": final_fit_sec,
        "held_out_test_metrics": test_metrics,
        "per_class_report": {
            lbl: {
                "precision": round(float(cls_rep[lbl]["precision"]), 4),
                "recall": round(float(cls_rep[lbl]["recall"]), 4),
                "f1": round(float(cls_rep[lbl]["f1-score"]), 4),
                "support": int(cls_rep[lbl]["support"]),
            }
            for lbl in labels_present
        },
        "confusion_matrix": {"labels": labels_present, "matrix": cm},
        "ablation_title_keywords_masked_test": ablation_metrics,
    }
    return report, bundle


def _score_ir_indices(
    top_ids: np.ndarray, norm_titles: pd.Series, target_title: str
) -> dict[str, float]:
    rels = [1 if norm_titles.iloc[j] == target_title else 0 for j in top_ids]
    mrr = next((1.0 / (rank + 1) for rank, r in enumerate(rels) if r == 1), 0.0)
    rec = 1.0 if any(rels) else 0.0
    ndcg = _ndcg_at_k(rels, k=10)
    return {"mrr_at_10": mrr, "recall_at_10": rec, "ndcg_at_10": ndcg}


def benchmark_retrieval_models(
    clean_df: pd.DataFrame, settings: AppSettings
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Compare Uniform TF-IDF, Weighted TF-IDF configs, Tuned BM25, Pure LSA, and Hybrid LSA."""
    seed = int(settings.config["ml"]["random_state"])
    norm_titles = clean_df["normalized_title"].fillna("")
    title_counts = norm_titles.value_counts()
    valid_titles = set(title_counts[title_counts >= 5].index) - {"", "Full-time"}
    eligible_idx = np.where(norm_titles.isin(valid_titles) & (clean_df["skills_count"] >= 3))[0]

    rng = np.random.default_rng(seed)
    all_800 = rng.choice(eligible_idx, size=min(800, len(eligible_idx)), replace=False)
    dev_queries = all_800[:400]
    test_queries = all_800[400:]

    titles_list = clean_df["title"].fillna("").tolist()
    skills_list = [
        " ".join(_split_json_skills(js)) for js in clean_df["skills_clean_json"].tolist()
    ]
    jds_list = clean_df["job_description"].fillna("").tolist()
    quals_list = clean_df["min_qual_text"].fillna("").tolist()
    body_list = [f"{jd} {q}".strip() for jd, q in zip(jds_list, quals_list, strict=False)]

    # Pre-build three index corpus variants + separate field matrices for fair comparison
    docs_unif = [
        f"{t} {s} {b}".strip() for t, s, b in zip(titles_list, skills_list, body_list, strict=False)
    ]
    docs_w221 = [
        f"{t} {t} {s} {s} {b}".strip()
        for t, s, b in zip(titles_list, skills_list, body_list, strict=False)
    ]
    docs_w131 = [
        f"{t} {s} {s} {s} {b}".strip()
        for t, s, b in zip(titles_list, skills_list, body_list, strict=False)
    ]

    def _fit_tfidf_lsa(docs: list[str]):
        vec = TfidfVectorizer(
            max_features=12000,
            min_df=3,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            dtype=np.float32,
        )
        X_tf = vec.fit_transform(docs)
        svd = TruncatedSVD(n_components=64, random_state=seed)
        norm = Normalizer(copy=False)
        X_l = norm.fit_transform(svd.fit_transform(X_tf)).astype(np.float32)
        return vec, svd, norm, X_tf, X_l

    vec_unif, svd_unif, norm_unif, X_unif, X_lsa_unif = _fit_tfidf_lsa(docs_unif)
    vec_w221, svd_w221, norm_w221, X_w221, X_lsa_221 = _fit_tfidf_lsa(docs_w221)
    vec_w131, svd_w131, norm_w131, X_w131, X_lsa_131 = _fit_tfidf_lsa(docs_w131)

    # Separate field TF-IDF matrices (title+skills vs body) for explicit field-weighted scoring
    vec_f_sk = TfidfVectorizer(
        max_features=6000, min_df=3, ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32
    )
    vec_f_bd = TfidfVectorizer(
        max_features=8000,
        min_df=3,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_f_sk = vec_f_sk.fit_transform(
        [f"{t} {s}".strip() for t, s in zip(titles_list, skills_list, strict=False)]
    )
    X_f_bd = vec_f_bd.fit_transform(body_list)

    tokens_unif_cache: dict[int, list[str]] = {}
    tokens_w131_cache: dict[int, list[str]] = {}

    def _get_toks(idx_i: int, weighted: bool) -> list[str]:
        cache = tokens_w131_cache if weighted else tokens_unif_cache
        if idx_i not in cache:
            src = docs_w131[idx_i] if weighted else docs_unif[idx_i]
            cache[idx_i] = _TOKEN_RE.findall(src.lower())
        return cache[idx_i]

    def _eval_query_set(q_indices: np.ndarray, configs: list[str]) -> dict[str, Any]:
        fold_splits = np.array_split(q_indices, 5)
        per_cfg_folds: dict[str, list[dict[str, float]]] = {c: [] for c in configs}
        per_cfg_times: dict[str, list[float]] = {c: [] for c in configs}

        for f_qs in fold_splits:
            acc: dict[str, list[dict[str, float]]] = {c: [] for c in configs}
            t_acc: dict[str, float] = {c: 0.0 for c in configs}

            for idx in f_qs:
                target_title = norm_titles.iloc[idx]
                q_skills = skills_list[idx]
                q_jd = jds_list[idx]
                q_text = f"{q_skills} {q_jd}".strip()

                # Precompute query vectors once
                t0 = time.perf_counter()
                s_unif = (X_unif @ vec_unif.transform([q_text]).T).toarray().ravel()
                s_unif[idx] = -1e9
                dt_unif = time.perf_counter() - t0

                t0 = time.perf_counter()
                q_tf_221 = vec_w221.transform([q_text])
                s_w221 = (X_w221 @ q_tf_221.T).toarray().ravel()
                s_w221[idx] = -1e9
                dt_w221 = time.perf_counter() - t0

                t0 = time.perf_counter()
                q_lsa_221 = (
                    norm_w221.transform(svd_w221.transform(q_tf_221)).astype(np.float32).ravel()
                )
                s_lsa_221 = X_lsa_221 @ q_lsa_221
                s_lsa_221[idx] = -1e9
                dt_lsa_221 = time.perf_counter() - t0

                t0 = time.perf_counter()
                q_tf_131 = vec_w131.transform([q_text])
                s_w131 = (X_w131 @ q_tf_131.T).toarray().ravel()
                s_w131[idx] = -1e9
                dt_w131 = time.perf_counter() - t0

                t0 = time.perf_counter()
                q_lsa_131 = (
                    norm_w131.transform(svd_w131.transform(q_tf_131)).astype(np.float32).ravel()
                )
                s_lsa_131 = X_lsa_131 @ q_lsa_131
                s_lsa_131[idx] = -1e9
                dt_lsa_131 = time.perf_counter() - t0

                t0 = time.perf_counter()
                s_field_sk = (X_f_sk @ vec_f_sk.transform([q_skills]).T).toarray().ravel()
                s_field_bd = (X_f_bd @ vec_f_bd.transform([q_jd]).T).toarray().ravel()
                s_field_cos = 0.55 * s_field_sk + 0.45 * s_field_bd
                s_field_cos[idx] = -1e9
                dt_field = time.perf_counter() - t0

                # Candidate pool for BM25 variants
                cand_pool = np.argpartition(s_w131, -200)[-200:]
                q_toks = _TOKEN_RE.findall(q_text.lower())

                results_map: dict[str, tuple[np.ndarray, float]] = {
                    "tfidf_uniform": (np.argsort(s_unif)[::-1][:10], dt_unif),
                    "tfidf_weighted_221": (np.argsort(s_w221)[::-1][:10], dt_w221),
                    "tfidf_weighted_131": (np.argsort(s_w131)[::-1][:10], dt_w131),
                    "tfidf_field_split_55_45": (np.argsort(s_field_cos)[::-1][:10], dt_field),
                    "lsa_64_dense": (np.argsort(s_lsa_221)[::-1][:10], dt_lsa_221),
                    "hybrid_w221_lsa_a55": (
                        np.argsort(0.55 * s_w221 + 0.45 * s_lsa_221)[::-1][:10],
                        dt_w221 + dt_lsa_221,
                    ),
                    "hybrid_w221_lsa_a80": (
                        np.argsort(0.80 * s_w221 + 0.20 * s_lsa_221)[::-1][:10],
                        dt_w221 + dt_lsa_221,
                    ),
                    "hybrid_w131_lsa_a85": (
                        np.argsort(0.85 * s_w131 + 0.15 * s_lsa_131)[::-1][:10],
                        dt_w131 + dt_lsa_131,
                    ),
                }

                for bm_name, weighted_doc, k1_val, b_val in [
                    ("bm25_default_k15_b75", False, 1.5, 0.75),
                    ("bm25_tuned_w_k12_b40", True, 1.2, 0.40),
                    ("bm25_tuned_w_k09_b25", True, 0.9, 0.25),
                ]:
                    if bm_name in configs:
                        tb0 = time.perf_counter()
                        pool_toks = [_get_toks(int(ci), weighted_doc) for ci in cand_pool]
                        bm = BM25Okapi(pool_toks, k1=k1_val, b=b_val)
                        sc = bm.get_scores(q_toks)
                        top_bm = cand_pool[np.argsort(sc)[::-1][:10]]
                        results_map[bm_name] = (
                            top_bm,
                            (dt_w131 if weighted_doc else dt_unif) + (time.perf_counter() - tb0),
                        )

                for cfg_name in configs:
                    top_ids, q_dt = results_map[cfg_name]
                    acc[cfg_name].append(_score_ir_indices(top_ids, norm_titles, target_title))
                    t_acc[cfg_name] += q_dt

            for cfg_name in configs:
                m_keys = ["mrr_at_10", "recall_at_10", "ndcg_at_10"]
                per_cfg_folds[cfg_name].append(
                    {mk: float(np.mean([r[mk] for r in acc[cfg_name]])) for mk in m_keys}
                )
                per_cfg_times[cfg_name].append(t_acc[cfg_name] / len(f_qs) * 1000.0)

        out: dict[str, Any] = {}
        for cfg_name in configs:
            folds = per_cfg_folds[cfg_name]
            out[cfg_name] = {
                "metrics_mean": {
                    k: round(float(np.mean([f[k] for f in folds])), 4)
                    for k in ["mrr_at_10", "recall_at_10", "ndcg_at_10"]
                },
                "metrics_std": {
                    k: round(float(np.std([f[k] for f in folds], ddof=1)), 4)
                    for k in ["mrr_at_10", "recall_at_10", "ndcg_at_10"]
                },
                "latency_ms_per_query": round(float(np.mean(per_cfg_times[cfg_name])), 2),
            }
        return out

    all_configs = [
        "tfidf_uniform",
        "tfidf_weighted_221",
        "tfidf_weighted_131",
        "tfidf_field_split_55_45",
        "lsa_64_dense",
        "hybrid_w221_lsa_a55",
        "hybrid_w221_lsa_a80",
        "hybrid_w131_lsa_a85",
        "bm25_default_k15_b75",
        "bm25_tuned_w_k12_b40",
        "bm25_tuned_w_k09_b25",
    ]
    cv_ir = _eval_query_set(dev_queries, all_configs)
    for cname, res in cv_ir.items():
        logger.info(
            "Retrieval CV [%s]: MRR@10=%.4f±%.4f | Recall@10=%.4f | %.1f ms/q",
            cname,
            res["metrics_mean"]["mrr_at_10"],
            res["metrics_std"]["mrr_at_10"],
            res["metrics_mean"]["recall_at_10"],
            res["latency_ms_per_query"],
        )

    winner = max(cv_ir, key=lambda k: cv_ir[k]["metrics_mean"]["mrr_at_10"])
    eval_cfgs = list(
        dict.fromkeys([winner, "hybrid_w221_lsa_a55", "tfidf_weighted_221", "tfidf_uniform"])
    )
    held_out_eval = _eval_query_set(test_queries, eval_cfgs)

    # Prepare updated search bundle mapping winner to compatible HybridSearchEngine index artifacts
    artifacts_bundle: dict[str, Any] | None = None
    job_ids_arr = clean_df["job_id"].to_numpy(dtype=np.int64)
    if winner in {"tfidf_weighted_131", "hybrid_w131_lsa_a85"}:
        artifacts_bundle = {
            "vectorizer": vec_w131,
            "svd": svd_w131,
            "normalizer": norm_w131,
            "X_lsa": X_lsa_131,
            "X_tfidf": X_w131.tocsr(),
            "job_ids": job_ids_arr,
            "winner_alpha": 1.0 if winner == "tfidf_weighted_131" else 0.85,
        }
    elif winner in {
        "tfidf_weighted_221",
        "hybrid_w221_lsa_a55",
        "hybrid_w221_lsa_a80",
        "lsa_64_dense",
    }:
        alpha_map = {
            "tfidf_weighted_221": 1.0,
            "hybrid_w221_lsa_a80": 0.80,
            "hybrid_w221_lsa_a55": 0.55,
            "lsa_64_dense": 0.0,
        }
        artifacts_bundle = {
            "vectorizer": vec_w221,
            "svd": svd_w221,
            "normalizer": norm_w221,
            "X_lsa": X_lsa_221,
            "X_tfidf": X_w221.tocsr(),
            "job_ids": job_ids_arr,
            "winner_alpha": alpha_map[winner],
        }
    elif winner == "tfidf_uniform":
        artifacts_bundle = {
            "vectorizer": vec_unif,
            "svd": svd_unif,
            "normalizer": norm_unif,
            "X_lsa": X_lsa_unif,
            "X_tfidf": X_unif.tocsr(),
            "job_ids": job_ids_arr,
            "winner_alpha": 1.0,
        }

    report = {
        "task": "job_retrieval",
        "corpus_size": int(len(clean_df)),
        "split": "Disjoint 400 dev queries (5 folds x 80) + 400 untouched held-out test queries (title masked)",
        "selection_criterion": "highest 5-fold dev CV mean MRR@10",
        "cv_results": cv_ir,
        "selected_winner": winner,
        "held_out_test_comparison": held_out_eval,
        "notes": {
            "index_size_estimate_mb": {
                "tfidf_csr_12k": round(
                    float(
                        (X_w221.data.nbytes + X_w221.indices.nbytes + X_w221.indptr.nbytes)
                        / (1024**2)
                    ),
                    2,
                ),
                "lsa_64_float32": round(float(X_lsa_221.nbytes / (1024**2)), 2),
            }
        },
    }
    return report, artifacts_bundle


def benchmark_clustering_models(
    clean_df: pd.DataFrame, settings: AppSettings
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Compare MiniBatchKMeans, KMeans, and Agglomerative (on hardware-safe subsets) across k."""
    seed = int(settings.config["ml"]["random_state"])
    min_df = int(settings.config["ml"]["skill_cluster_min_df"])
    k_candidates = [8, 10, 12, 14, 16]

    tagged = clean_df[clean_df["skills_count"] >= 2].copy().reset_index(drop=True)
    dev_df, test_df = train_test_split(tagged, test_size=0.2, random_state=seed)
    dev_df = dev_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    dev_docs = [_split_json_skills(js) for js in dev_df["skills_clean_json"]]
    test_docs = [_split_json_skills(js) for js in test_df["skills_clean_json"]]

    vec = CountVectorizer(analyzer=lambda x: x, lowercase=False, min_df=min_df, binary=True)
    X_dev_bin = vec.fit_transform(dev_docs)
    X_test_bin = vec.transform(test_docs)

    svd = TruncatedSVD(n_components=30, random_state=seed)
    norm = Normalizer(copy=False)
    X_dev_emb = norm.fit_transform(svd.fit_transform(X_dev_bin)).astype(np.float32)
    X_test_emb = norm.transform(svd.transform(X_test_bin)).astype(np.float32)

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    fold_splits = list(kf.split(X_dev_emb))

    # Compare all 3 methods on the exact same 5 validation slices (5,000 rows per fold for Agglomerative RAM safety)
    rng = np.random.default_rng(seed)
    cv_results: dict[str, Any] = {}

    for k in k_candidates:
        for algo in ["minibatch_kmeans", "kmeans", "agglomerative_ward_5k"]:
            sil_list: list[float] = []
            ch_list: list[float] = []
            fit_secs: list[float] = []

            for tr_i, va_i in fold_splits:
                va_sub = va_i if len(va_i) <= 5000 else rng.choice(va_i, size=5000, replace=False)
                if algo == "minibatch_kmeans":
                    t0 = time.perf_counter()
                    m = MiniBatchKMeans(
                        n_clusters=k, random_state=seed, batch_size=2048, n_init=5
                    ).fit(X_dev_emb[tr_i])
                    fit_secs.append(time.perf_counter() - t0)
                    lbls = m.predict(X_dev_emb[va_sub])
                elif algo == "kmeans":
                    t0 = time.perf_counter()
                    m = KMeans(n_clusters=k, random_state=seed, n_init=5).fit(X_dev_emb[tr_i])
                    fit_secs.append(time.perf_counter() - t0)
                    lbls = m.predict(X_dev_emb[va_sub])
                else:
                    # Agglomerative Ward on Euclidean unit vectors == cosine Ward; full 80k would take ~25.8 GB RAM
                    t0 = time.perf_counter()
                    m = AgglomerativeClustering(n_clusters=k, linkage="ward")
                    lbls = m.fit_predict(X_dev_emb[va_sub])
                    fit_secs.append(time.perf_counter() - t0)

                sil_list.append(float(silhouette_score(X_dev_emb[va_sub], lbls, metric="cosine")))
                ch_list.append(float(calinski_harabasz_score(X_dev_emb[va_sub], lbls)))

            key = f"{algo}_k{k}"
            cv_results[key] = {
                "algorithm": algo,
                "k": k,
                "silhouette_mean": round(float(np.mean(sil_list)), 4),
                "silhouette_std": round(float(np.std(sil_list, ddof=1)), 4),
                "calinski_harabasz_mean": round(float(np.mean(ch_list)), 1),
                "fit_sec_mean": round(float(np.mean(fit_secs)), 2),
                "full_corpus_feasible": algo != "agglomerative_ward_5k",
            }
            logger.info(
                "Clustering CV [%s]: sil=%.4f±%.4f | CH=%.1f | fit=%.2fs",
                key,
                cv_results[key]["silhouette_mean"],
                cv_results[key]["silhouette_std"],
                cv_results[key]["calinski_harabasz_mean"],
                cv_results[key]["fit_sec_mean"],
            )

    # Pick winner among full-corpus-feasible methods by highest CV cosine silhouette mean
    feasible = {k: v for k, v in cv_results.items() if v["full_corpus_feasible"]}
    winner_key = max(feasible, key=lambda k: feasible[k]["silhouette_mean"])
    win_algo = feasible[winner_key]["algorithm"]
    win_k = int(feasible[winner_key]["k"])

    # Evaluate final winner ONCE on untouched held-out test split (and refit on full corpus for analytics)
    if win_algo == "kmeans":
        dev_model = KMeans(n_clusters=win_k, random_state=seed, n_init=5).fit(X_dev_emb)
    else:
        dev_model = MiniBatchKMeans(
            n_clusters=win_k, random_state=seed, batch_size=2048, n_init=5
        ).fit(X_dev_emb)

    test_sub = rng.choice(len(X_test_emb), size=min(8000, len(X_test_emb)), replace=False)
    test_lbls = dev_model.predict(X_test_emb[test_sub])
    held_out_sil = round(
        float(silhouette_score(X_test_emb[test_sub], test_lbls, metric="cosine")), 4
    )
    held_out_ch = round(float(calinski_harabasz_score(X_test_emb[test_sub], test_lbls)), 1)

    # Fit winning clustering on full tagged corpus to refresh cluster summaries if winner changed
    full_docs = [_split_json_skills(js) for js in tagged["skills_clean_json"]]
    full_vec = CountVectorizer(analyzer=lambda x: x, lowercase=False, min_df=min_df, binary=True)
    X_full_bin = full_vec.fit_transform(full_docs)
    full_vocab = np.array(full_vec.get_feature_names_out())
    full_emb = (
        Normalizer(copy=False)
        .fit_transform(TruncatedSVD(n_components=30, random_state=seed).fit_transform(X_full_bin))
        .astype(np.float32)
    )

    if win_algo == "kmeans":
        full_labels = KMeans(n_clusters=win_k, random_state=seed, n_init=5).fit_predict(full_emb)
    else:
        full_labels = MiniBatchKMeans(
            n_clusters=win_k, random_state=seed, batch_size=2048, n_init=5
        ).fit_predict(full_emb)

    clusters_summary = _summarize_skill_clusters(tagged, X_full_bin, full_vocab, full_labels, win_k)

    cluster_payload = {
        "tagged_postings_clustered": int(len(tagged)),
        "vocabulary_size": int(len(full_vocab)),
        "svd_components": 30,
        "selected_algorithm": win_algo,
        "selected_k": win_k,
        "silhouette_scores": {
            str(v["k"]): v["silhouette_mean"]
            for v in cv_results.values()
            if v["algorithm"] == win_algo
        },
        "clusters": clusters_summary,
    }

    report = {
        "task": "skills_clustering",
        "split": "80/20 dev/test split; 5-fold CV on dev (64,176 rows), untouched held-out test (16,044 rows)",
        "hardware_constraint_note": "Full N=80,220 Agglomerative requires ~25.8 GB RAM for pairwise distances (> 5.07 GB available); evaluated fairly on identical 5,000-row validation slices.",
        "selection_criterion": "highest 5-fold CV mean cosine Silhouette score among full-corpus-feasible methods",
        "cv_results": cv_results,
        "selected_winner": winner_key,
        "selected_algorithm": win_algo,
        "selected_k": win_k,
        "held_out_test_metrics": {
            "cosine_silhouette": held_out_sil,
            "calinski_harabasz": held_out_ch,
            "test_eval_sample": int(len(test_sub)),
        },
    }
    return report, cluster_payload


def _prepare_skill_clustering_splits(
    clean_df: pd.DataFrame, *, min_df: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Any, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare identical 80/20 dev/test split and dev-fit SVD-30 L2 embeddings."""
    tagged = clean_df[clean_df["skills_count"] >= 2].copy().reset_index(drop=True)
    dev_df, test_df = train_test_split(tagged, test_size=0.2, random_state=seed)
    dev_df = dev_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    dev_docs = [_split_json_skills(js) for js in dev_df["skills_clean_json"]]
    test_docs = [_split_json_skills(js) for js in test_df["skills_clean_json"]]

    vec = CountVectorizer(analyzer=lambda x: x, lowercase=False, min_df=min_df, binary=True)
    X_dev_bin = vec.fit_transform(dev_docs)
    dev_vocab = np.array(vec.get_feature_names_out())

    svd = TruncatedSVD(n_components=30, random_state=seed)
    norm = Normalizer(copy=False)
    X_dev_emb = norm.fit_transform(svd.fit_transform(X_dev_bin)).astype(np.float32)
    X_test_emb = norm.transform(svd.transform(vec.transform(test_docs))).astype(np.float32)
    return tagged, dev_df, test_df, X_dev_bin, dev_vocab, X_dev_emb, X_test_emb


def _summarize_skill_clusters(
    df_subset: pd.DataFrame,
    X_bin: Any,
    vocab: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
) -> list[dict[str, Any]]:
    """Build per-cluster size, top skills, compensation, and sample titles without duplicating logic."""
    n_rows = len(df_subset)
    clusters_summary: list[dict[str, Any]] = []
    for cid in range(n_clusters):
        mask = labels == cid
        c_size = int(mask.sum())
        if c_size == 0:
            continue
        skill_freq = np.asarray(X_bin[mask].sum(axis=0)).ravel()
        top_idx = np.argsort(skill_freq)[::-1][:8]
        top_skills = [
            {
                "skill": str(vocab[i]),
                "share_pct": round(float(skill_freq[i] / c_size * 100), 1),
            }
            for i in top_idx
            if skill_freq[i] > 0
        ]
        sub = df_subset[mask]
        sal_sub = sub.loc[sub["is_clean_usd_salary"], "annual_usd_clean"]
        med_usd = round(float(sal_sub.median()), 0) if len(sal_sub) >= 15 else None
        top_wm = (
            str(sub["work_model_clean"].dropna().mode().iloc[0])
            if sub["work_model_clean"].notna().any()
            else "Unspecified"
        )
        top_titles = [str(t) for t in sub["title"].value_counts().head(4).index.tolist()]
        clusters_summary.append(
            {
                "cluster_id": int(cid),
                "label": " / ".join(s["skill"] for s in top_skills[:3]),
                "size": c_size,
                "share_pct": round(float(c_size / n_rows * 100), 2),
                "median_annual_usd": med_usd,
                "salary_sample_count": int(len(sal_sub)),
                "dominant_work_model": top_wm,
                "top_skills": top_skills,
                "sample_titles": top_titles,
            }
        )
    clusters_summary.sort(key=lambda x: -x["size"])
    return clusters_summary


def benchmark_clustering_followup_dev(
    clean_df: pd.DataFrame,
    settings: AppSettings,
    k_values: list[int] | None = None,
) -> dict[str, Any]:
    """
    Focused development-only clustering sweep across k=12..24 using 5-fold CV on dev rows only.

    Leaves the held-out test split (16,044 rows) strictly untouched until final selection.
    """
    seed = int(settings.config["ml"]["random_state"])
    min_df = int(settings.config["ml"]["skill_cluster_min_df"])
    ks = k_values or list(range(12, 25))

    _, dev_df, _, X_dev_bin, dev_vocab, X_dev_emb, _ = _prepare_skill_clustering_splits(
        clean_df, min_df=min_df, seed=seed
    )

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)
    paired_folds = [
        (tr_i, va_i if len(va_i) <= 5000 else rng.choice(va_i, size=5000, replace=False))
        for tr_i, va_i in kf.split(X_dev_emb)
    ]

    results_by_k: dict[str, Any] = {}
    for k in ks:
        sil_list: list[float] = []
        ch_list: list[float] = []
        fit_secs: list[float] = []
        for tr_i, va_sub in paired_folds:
            t0 = time.perf_counter()
            m = KMeans(n_clusters=k, random_state=seed, n_init=5).fit(X_dev_emb[tr_i])
            fit_secs.append(time.perf_counter() - t0)
            lbls = m.predict(X_dev_emb[va_sub])
            sil_list.append(float(silhouette_score(X_dev_emb[va_sub], lbls, metric="cosine")))
            ch_list.append(float(calinski_harabasz_score(X_dev_emb[va_sub], lbls)))

        dev_full_model = KMeans(n_clusters=k, random_state=seed, n_init=5).fit(X_dev_emb)
        dev_summaries = _summarize_skill_clusters(
            dev_df, X_dev_bin, dev_vocab, dev_full_model.labels_, k
        )
        sizes = np.array([c["size"] for c in dev_summaries], dtype=np.float64)
        shares = np.array([c["share_pct"] for c in dev_summaries], dtype=np.float64)
        top1_purity = [c["top_skills"][0]["share_pct"] for c in dev_summaries if c["top_skills"]]
        med_wages = [
            c["median_annual_usd"] for c in dev_summaries if c["median_annual_usd"] is not None
        ]
        labels_3 = [c["label"] for c in dev_summaries]
        top2_pairs = [
            tuple(s["skill"] for s in c["top_skills"][:2])
            for c in dev_summaries
            if len(c["top_skills"]) >= 2
        ]

        results_by_k[str(k)] = {
            "k": int(k),
            "silhouette_mean": round(float(np.mean(sil_list)), 4),
            "silhouette_std": round(float(np.std(sil_list, ddof=1)), 4),
            "calinski_harabasz_mean": round(float(np.mean(ch_list)), 1),
            "calinski_harabasz_std": round(float(np.std(ch_list, ddof=1)), 1),
            "fit_sec_mean": round(float(np.mean(fit_secs)), 2),
            "dev_inertia": round(float(dev_full_model.inertia_), 1),
            "size_stats": {
                "min_size": int(sizes.min()),
                "median_size": int(np.median(sizes)),
                "max_size": int(sizes.max()),
                "min_share_pct": round(float(shares.min()), 2),
                "max_share_pct": round(float(shares.max()), 2),
                "size_cv": round(float(sizes.std() / sizes.mean()), 3),
                "clusters_below_2pct": int(np.sum(shares < 2.0)),
            },
            "interpretability": {
                "unique_top3_labels": len(set(labels_3)),
                "unique_top2_pairs": len(set(top2_pairs)),
                "mean_top1_skill_share_pct": round(float(np.mean(top1_purity)), 1),
                "median_usd_min": float(min(med_wages)) if med_wages else None,
                "median_usd_max": float(max(med_wages)) if med_wages else None,
                "median_usd_std": round(float(np.std(med_wages)), 0) if med_wages else None,
            },
            "dev_clusters": [
                {
                    "cluster_id": c["cluster_id"],
                    "size": c["size"],
                    "share_pct": c["share_pct"],
                    "label": c["label"],
                    "median_annual_usd": c["median_annual_usd"],
                }
                for c in dev_summaries
            ],
        }
        logger.info(
            "Dev Follow-up k=%d: sil=%.4f±%.4f | CH=%.1f±%.1f | min=%.2f%% max=%.2f%% | uniqTop2=%d/%d | top1=%.1f%%",
            k,
            results_by_k[str(k)]["silhouette_mean"],
            results_by_k[str(k)]["silhouette_std"],
            results_by_k[str(k)]["calinski_harabasz_mean"],
            results_by_k[str(k)]["calinski_harabasz_std"],
            results_by_k[str(k)]["size_stats"]["min_share_pct"],
            results_by_k[str(k)]["size_stats"]["max_share_pct"],
            results_by_k[str(k)]["interpretability"]["unique_top2_pairs"],
            k,
            results_by_k[str(k)]["interpretability"]["mean_top1_skill_share_pct"],
        )

    return {
        "task": "skills_clustering_followup_dev",
        "split": "Dev-only 5-fold CV on 64,176 rows (paired 5,000-row validation slices); 16,044-row test set UNTOUCHED",
        "k_values": [int(k) for k in ks],
        "dev_results": results_by_k,
    }


def evaluate_selected_clustering_k(
    clean_df: pd.DataFrame,
    settings: AppSettings,
    *,
    selected_k: int,
    dev_followup_report: dict[str, Any],
    justification: str,
    promote: bool = True,
) -> dict[str, Any]:
    """Evaluate a dev-selected KMeans k ONCE on the untouched test split and optionally update artifacts."""
    seed = int(settings.config["ml"]["random_state"])
    min_df = int(settings.config["ml"]["skill_cluster_min_df"])
    tagged, _, _, _, _, X_dev_emb, X_test_emb = _prepare_skill_clustering_splits(
        clean_df, min_df=min_df, seed=seed
    )

    dev_model = KMeans(n_clusters=selected_k, random_state=seed, n_init=5).fit(X_dev_emb)
    rng = np.random.default_rng(seed)
    test_sub = rng.choice(len(X_test_emb), size=min(8000, len(X_test_emb)), replace=False)
    test_lbls = dev_model.predict(X_test_emb[test_sub])
    held_out_sil = round(
        float(silhouette_score(X_test_emb[test_sub], test_lbls, metric="cosine")), 4
    )
    held_out_ch = round(float(calinski_harabasz_score(X_test_emb[test_sub], test_lbls)), 1)

    if promote:
        full_docs = [_split_json_skills(js) for js in tagged["skills_clean_json"]]
        full_vec = CountVectorizer(
            analyzer=lambda x: x, lowercase=False, min_df=min_df, binary=True
        )
        X_full_bin = full_vec.fit_transform(full_docs)
        full_vocab = np.array(full_vec.get_feature_names_out())
        full_emb = (
            Normalizer(copy=False)
            .fit_transform(
                TruncatedSVD(n_components=30, random_state=seed).fit_transform(X_full_bin)
            )
            .astype(np.float32)
        )
        full_labels = KMeans(n_clusters=selected_k, random_state=seed, n_init=5).fit_predict(
            full_emb
        )
        clusters_summary = _summarize_skill_clusters(
            tagged, X_full_bin, full_vocab, full_labels, selected_k
        )
        sil_scores = {
            k: v["silhouette_mean"] for k, v in dev_followup_report["dev_results"].items()
        }
        cluster_payload = {
            "tagged_postings_clustered": int(len(tagged)),
            "vocabulary_size": int(len(full_vocab)),
            "svd_components": 30,
            "selected_algorithm": "kmeans",
            "selected_k": int(selected_k),
            "silhouette_scores": sil_scores,
            "clusters": clusters_summary,
        }
        if settings.analytics_summary_path.exists():
            analytics = json.loads(settings.analytics_summary_path.read_text(encoding="utf-8"))
            analytics.setdefault("skills_intelligence", {})["clustering"] = cluster_payload
            settings.analytics_summary_path.write_text(
                json.dumps(analytics, indent=2), encoding="utf-8"
            )

    final_followup = {
        **dev_followup_report,
        "selected_k": int(selected_k),
        "justification": justification,
        "held_out_test_metrics": {
            "cosine_silhouette": held_out_sil,
            "calinski_harabasz": held_out_ch,
            "test_eval_sample": int(len(test_sub)),
        },
    }
    bench_path = settings.models_dir / "final_benchmark.json"
    if bench_path.exists():
        full_bench = json.loads(bench_path.read_text(encoding="utf-8"))
        full_bench["skills_clustering_followup"] = final_followup
        if promote:
            full_bench["skills_clustering"]["selected_winner"] = f"kmeans_k{selected_k}"
            full_bench["skills_clustering"]["selected_k"] = int(selected_k)
            full_bench["skills_clustering"]["held_out_test_metrics"] = final_followup[
                "held_out_test_metrics"
            ]
        bench_path.write_text(json.dumps(full_bench, indent=2), encoding="utf-8")

    if promote and settings.registry_path.exists():
        reg = json.loads(settings.registry_path.read_text(encoding="utf-8"))
        reg["retrieval_and_skills"]["clustering"] = {
            "selected_algorithm": "kmeans",
            "selected_k": int(selected_k),
            "held_out_test_metrics": final_followup["held_out_test_metrics"],
        }
        if "final_benchmark" in reg:
            reg["final_benchmark"]["skills_clustering_followup"] = final_followup
            reg["final_benchmark"]["skills_clustering"]["selected_winner"] = f"kmeans_k{selected_k}"
            reg["final_benchmark"]["skills_clustering"]["selected_k"] = int(selected_k)
            reg["final_benchmark"]["skills_clustering"]["held_out_test_metrics"] = final_followup[
                "held_out_test_metrics"
            ]
        settings.registry_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")

    return final_followup


def run_all_benchmarks(
    *, promote_winners: bool = True, settings: AppSettings | None = None
) -> dict[str, Any]:
    """Run all 4 focused benchmarks and optionally promote CV-selected winners to production artifacts."""
    cfg = settings or get_settings()
    clean_df = pd.read_parquet(cfg.clean_parquet_path)

    sal_rep, sal_bundle = benchmark_salary_models(clean_df, cfg)
    sen_rep, sen_bundle = benchmark_seniority_models(clean_df, cfg)
    ret_rep, ret_bundle = benchmark_retrieval_models(clean_df, cfg)
    cl_rep, cl_payload = benchmark_clustering_models(clean_df, cfg)

    if promote_winners:
        # Update artifacts only when benchmark selected a winner (preserving API contracts)
        if sal_bundle is not None:
            joblib.dump(sal_bundle, cfg.models_dir / "salary_pipeline.joblib", compress=3)
        if sen_bundle is not None:
            joblib.dump(sen_bundle, cfg.models_dir / "level_pipeline.joblib", compress=3)
        if ret_bundle is not None:
            joblib.dump(
                {
                    "vectorizer": ret_bundle["vectorizer"],
                    "svd": ret_bundle["svd"],
                    "normalizer": ret_bundle["normalizer"],
                    "default_alpha": ret_bundle.get("winner_alpha", 0.55),
                },
                cfg.models_dir / "retrieval_vectorizer.joblib",
                compress=3,
            )
            np.savez_compressed(
                cfg.models_dir / "retrieval_index.npz",
                X_lsa=ret_bundle["X_lsa"],
                job_ids=ret_bundle["job_ids"],
            )
            sparse.save_npz(cfg.models_dir / "retrieval_tfidf.npz", ret_bundle["X_tfidf"])
        if cl_payload is not None and cfg.analytics_summary_path.exists():
            analytics = json.loads(cfg.analytics_summary_path.read_text(encoding="utf-8"))
            analytics.setdefault("skills_intelligence", {})["clustering"] = cl_payload
            cfg.analytics_summary_path.write_text(json.dumps(analytics, indent=2), encoding="utf-8")

    # Record complete benchmark results
    full_benchmark = {
        "salary_regression": sal_rep,
        "seniority_classification": sen_rep,
        "job_retrieval": ret_rep,
        "skills_clustering": cl_rep,
    }
    bench_path = cfg.models_dir / "final_benchmark.json"
    bench_path.write_text(json.dumps(full_benchmark, indent=2), encoding="utf-8")

    if cfg.registry_path.exists():
        reg = json.loads(cfg.registry_path.read_text(encoding="utf-8"))
        reg["final_benchmark"] = full_benchmark
        reg["salary_model"]["selected_model"] = sal_rep["selected_winner"]
        reg["salary_model"]["held_out_test_metrics"] = sal_rep["held_out_test_metrics"]
        reg["salary_model"]["top_drivers"] = sal_rep["top_drivers"]
        reg["seniority_model"]["selected_model"] = sen_rep["selected_winner"]
        reg["seniority_model"]["held_out_test_metrics"] = sen_rep["held_out_test_metrics"]
        reg["seniority_model"]["ablation_title_keywords_masked_test"] = sen_rep[
            "ablation_title_keywords_masked_test"
        ]
        reg["retrieval_and_skills"]["clustering"] = {
            "selected_algorithm": cl_rep["selected_algorithm"],
            "selected_k": cl_rep["selected_k"],
            "held_out_test_metrics": cl_rep["held_out_test_metrics"],
        }
        reg["retrieval_and_skills"]["retrieval"]["selected_winner"] = ret_rep["selected_winner"]
        reg["retrieval_and_skills"]["retrieval"]["held_out_test_comparison"] = ret_rep[
            "held_out_test_comparison"
        ]
        cfg.registry_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")

    return full_benchmark
