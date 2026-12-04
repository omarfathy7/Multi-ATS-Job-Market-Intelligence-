"""Company-grouped regression pipeline for Annualized USD Compensation prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from job_intel.config import AppSettings, get_logger, get_settings
from job_intel.ml.features import (
    build_feature_dataframe,
    build_numeric_target_metrics,
    build_sparse_preprocessor,
    prepare_inference_frame,
)

logger = get_logger(__name__)

SALARY_CAT_COLS_NO_BASIS = [
    "job_level_clean",
    "work_model_clean",
    "employment_type_clean",
    "us_state",
    "ats_clean",
]
SALARY_CAT_COLS_WITH_BASIS = [*SALARY_CAT_COLS_NO_BASIS, "pay_basis_clean"]
SALARY_NUM_COLS = ["skills_count", "desc_word_count"]


def _to_dense(matrix: Any) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def _make_salary_pipeline(
    estimator: Any, categorical_cols: list[str], *, use_svd_dense: bool = False
) -> TransformedTargetRegressor:
    prep = build_sparse_preprocessor(
        categorical_cols=categorical_cols,
        numeric_cols=SALARY_NUM_COLS,
        title_max_features=2500,
        skills_max_features=2000,
        body_max_features=3000,
    )
    steps: list[tuple[str, Any]] = [("prep", prep)]
    if use_svd_dense:
        steps.append(("svd", TruncatedSVD(n_components=48, random_state=42)))
        steps.append(("dense", FunctionTransformer(_to_dense, validate=False)))
    steps.append(("model", estimator))

    return TransformedTargetRegressor(
        regressor=Pipeline(steps),
        func=np.log1p,
        inverse_func=np.expm1,
    )


def _evaluate_cv_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: pd.Series,
    categorical_cols: list[str],
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Run company-grouped K-fold CV across candidate regressors."""
    gkf = GroupKFold(n_splits=n_splits)
    candidates = {
        "dummy_median": lambda: _make_salary_pipeline(
            DummyRegressor(strategy="median"), categorical_cols
        ),
        "ridge": lambda: _make_salary_pipeline(Ridge(alpha=5.0), categorical_cols),
        "hist_gb_svd": lambda: _make_salary_pipeline(
            HistGradientBoostingRegressor(
                max_iter=200,
                max_depth=8,
                learning_rate=0.07,
                random_state=random_state,
            ),
            categorical_cols,
            use_svd_dense=True,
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
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            ),
            categorical_cols,
        ),
    }

    results: dict[str, dict[str, float]] = {}
    for name, builder in candidates.items():
        oof_preds = np.zeros(len(y_train), dtype=np.float64)
        for tr_idx, va_idx in gkf.split(X_train, y_train, groups=groups_train):
            pipe = builder()
            pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            oof_preds[va_idx] = pipe.predict(X_train.iloc[va_idx])
        metrics = build_numeric_target_metrics(y_train, oof_preds)
        results[name] = metrics
        logger.info("Salary CV [%s]: %s", name, metrics)
    return results


def _extract_top_drivers(
    model_ttr: TransformedTargetRegressor, top_n: int = 15
) -> list[dict[str, Any]]:
    """Extract top feature importances or weights from the fitted pipeline."""
    pipe = model_ttr.regressor_
    prep = pipe.named_steps["prep"]
    est = pipe.named_steps["model"]
    try:
        names = (
            [
                f"title:{n}"
                for n in prep.named_transformers_["title_tfidf"]
                .named_steps["tfidf"]
                .get_feature_names_out()
            ]
            + [
                f"skill:{n}"
                for n in prep.named_transformers_["skills_tfidf"]
                .named_steps["tfidf"]
                .get_feature_names_out()
            ]
            + [
                f"body:{n}"
                for n in prep.named_transformers_["body_tfidf"]
                .named_steps["tfidf"]
                .get_feature_names_out()
            ]
            + list(prep.named_transformers_["cat"].named_steps["ohe"].get_feature_names_out())
            + list(SALARY_NUM_COLS)
        )
    except Exception:
        return []

    if hasattr(est, "feature_importances_"):
        vals = np.asarray(est.feature_importances_, dtype=np.float64)
        order = np.argsort(vals)[::-1][:top_n]
        return [
            {"feature": str(names[i]), "importance": round(float(vals[i]), 2)}
            for i in order
            if vals[i] > 0
        ]
    if hasattr(est, "coef_"):
        vals = np.abs(np.asarray(est.coef_, dtype=np.float64)).ravel()
        order = np.argsort(vals)[::-1][:top_n]
        return [{"feature": str(names[i]), "importance": round(float(vals[i]), 4)} for i in order]
    return []


def train_and_evaluate_salary_model(
    clean_df: pd.DataFrame, settings: AppSettings | None = None
) -> dict[str, Any]:
    """Train, benchmark, ablate, evaluate, and save the annualized USD salary pipeline."""
    cfg = settings or get_settings()
    ml_cfg = cfg.config["ml"]
    seed = int(ml_cfg["random_state"])
    test_size = float(ml_cfg["test_size"])
    cv_folds = int(ml_cfg["cv_folds"])

    sal_df = clean_df[clean_df["is_clean_usd_salary"]].copy().reset_index(drop=True)
    if len(sal_df) < 100:
        raise ValueError(f"Insufficient clean USD salary rows ({len(sal_df)}) for training.")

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

    logger.info(
        "Salary dataset split (grouped by company_name): train=%d (%d companies), test=%d (%d companies)",
        len(X_train),
        groups_train.nunique(),
        len(X_test),
        groups_all.iloc[test_idx].nunique(),
    )

    # Primary benchmark: role + skills + level + location (no pay_basis shortcut)
    cv_no_basis = _evaluate_cv_models(
        X_train,
        y_train,
        groups_train,
        SALARY_CAT_COLS_NO_BASIS,
        n_splits=cv_folds,
        random_state=seed,
    )
    best_name = min(cv_no_basis, key=lambda k: cv_no_basis[k]["rmsle"])

    if best_name == "lightgbm":
        best_est = LGBMRegressor(
            n_estimators=250,
            learning_rate=0.07,
            num_leaves=31,
            max_bin=63,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.4,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        final_pipe = _make_salary_pipeline(best_est, SALARY_CAT_COLS_NO_BASIS)
    elif best_name == "hist_gb_svd":
        final_pipe = _make_salary_pipeline(
            HistGradientBoostingRegressor(
                max_iter=200, max_depth=8, learning_rate=0.07, random_state=seed
            ),
            SALARY_CAT_COLS_NO_BASIS,
            use_svd_dense=True,
        )
    else:
        final_pipe = _make_salary_pipeline(Ridge(alpha=5.0), SALARY_CAT_COLS_NO_BASIS)

    final_pipe.fit(X_train, y_train)
    test_pred = np.clip(final_pipe.predict(X_test), a_min=1.0, a_max=None)
    test_metrics = build_numeric_target_metrics(y_test, test_pred)

    # Stratified error analysis by hourly vs yearly pay basis
    stratified_test = {}
    for basis_val in ["hourly", "yearly"]:
        mask = (basis_test == basis_val).to_numpy()
        if mask.sum() > 0:
            stratified_test[basis_val] = {
                "count": int(mask.sum()),
                **build_numeric_target_metrics(y_test[mask], test_pred[mask]),
            }

    # Empirical log-residual std for calibrated ~80% prediction interval
    log_residuals = np.log1p(y_test) - np.log1p(test_pred)
    residual_log_std = float(np.std(log_residuals))

    # Worst-error diagnostics (sanitized summary without dumping sensitive paths)
    abs_err = np.abs(y_test - test_pred)
    worst_order = np.argsort(abs_err)[::-1][:5]
    worst_errors = [
        {
            "title": str(sal_df.iloc[test_idx[i]]["title"])[:80],
            "job_level": str(sal_df.iloc[test_idx[i]]["job_level_clean"] or "Unspecified"),
            "pay_basis": str(basis_test.iloc[i]),
            "actual_usd": round(float(y_test[i]), 0),
            "predicted_usd": round(float(test_pred[i]), 0),
        }
        for i in worst_order
    ]

    # Ablation: include pay_basis_clean (hourly vs yearly) to quantify regime separation
    ablation_pipe = _make_salary_pipeline(
        LGBMRegressor(
            n_estimators=250,
            learning_rate=0.07,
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
        SALARY_CAT_COLS_WITH_BASIS,
    )
    ablation_pipe.fit(X_train, y_train)
    ablation_pred = np.clip(ablation_pipe.predict(X_test), a_min=1.0, a_max=None)
    ablation_with_basis_metrics = build_numeric_target_metrics(y_test, ablation_pred)

    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = cfg.models_dir / "salary_pipeline.joblib"
    bundle = {
        "pipeline": final_pipe,
        "residual_log_std": residual_log_std,
        "model_name": best_name,
        "features": SALARY_CAT_COLS_NO_BASIS + SALARY_NUM_COLS,
    }
    joblib.dump(bundle, artifact_path, compress=3)
    logger.info("Saved salary model bundle to %s (test=%s)", artifact_path, test_metrics)

    return {
        "task": "annualized_usd_salary_regression",
        "target": "log1p(annual_usd_clean)",
        "split_strategy": "GroupShuffleSplit(80/20) + 5-fold GroupKFold on company_name",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_companies": int(groups_train.nunique()),
        "test_companies": int(groups_all.iloc[test_idx].nunique()),
        "selected_model": best_name,
        "cv_comparison_no_pay_basis": cv_no_basis,
        "held_out_test_metrics": test_metrics,
        "stratified_test_by_pay_basis": stratified_test,
        "ablation_with_pay_basis_test": ablation_with_basis_metrics,
        "residual_log_std": round(residual_log_std, 4),
        "top_drivers": _extract_top_drivers(final_pipe, top_n=15),
        "sample_worst_errors": worst_errors,
        "artifact_path": str(artifact_path.name),
    }


def load_salary_bundle(models_dir: Path) -> dict[str, Any]:
    """Load persisted salary model bundle."""
    return joblib.load(models_dir / "salary_pipeline.joblib")


def predict_salary(
    bundle: dict[str, Any],
    *,
    title: str,
    skills: list[str] | str = "",
    description: str = "",
    work_model: str | None = None,
    job_level: str | None = None,
    employment_type: str | None = None,
    us_state: str | None = None,
    ats_name: str | None = None,
) -> dict[str, Any]:
    """Run single-posting salary inference with calibrated empirical 80% range."""
    frame = prepare_inference_frame(
        title=title,
        skills=skills,
        description=description,
        work_model=work_model,
        job_level=job_level,
        employment_type=employment_type,
        us_state=us_state,
        country="United States",
        ats_name=ats_name,
    )
    pipe = bundle["pipeline"]
    pred = float(np.clip(pipe.predict(frame)[0], a_min=15000.0, a_max=1000000.0))
    sigma = float(bundle.get("residual_log_std", 0.35))
    low = float(np.expm1(max(0.0, np.log1p(pred) - 1.2816 * sigma)))
    high = float(np.expm1(np.log1p(pred) + 1.2816 * sigma))
    return {
        "predicted_annual_usd": round(pred, 0),
        "interval_80_low_usd": round(max(15000.0, low), 0),
        "interval_80_high_usd": round(min(1000000.0, high), 0),
        "predicted_hourly_equiv_usd": round(pred / 2080.0, 2),
        "model_name": bundle.get("model_name", "lightgbm"),
    }
