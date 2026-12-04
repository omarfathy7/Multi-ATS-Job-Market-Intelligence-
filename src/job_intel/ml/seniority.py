"""Company-grouped multi-class classification for job seniority prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from job_intel.config import AppSettings, get_logger, get_settings
from job_intel.ml.features import (
    build_feature_dataframe,
    build_sparse_preprocessor,
    prepare_inference_frame,
)

logger = get_logger(__name__)

SENIORITY_CLASSES = ["Intern", "Entry", "Mid", "Senior", "Leadership"]
SENIORITY_CAT_COLS = ["work_model_clean", "employment_type_clean", "country_clean", "ats_clean"]
SENIORITY_NUM_COLS = ["skills_count", "desc_word_count"]


def _make_seniority_pipeline(estimator: Any) -> Pipeline:
    prep = build_sparse_preprocessor(
        categorical_cols=SENIORITY_CAT_COLS,
        numeric_cols=SENIORITY_NUM_COLS,
        title_max_features=2500,
        skills_max_features=2000,
        body_max_features=3000,
    )
    return Pipeline([("prep", prep), ("clf", estimator)])


def _eval_cls_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
    }


def _evaluate_grouped_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: pd.Series,
    n_splits: int = 4,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    candidates = {
        "dummy_majority": lambda: _make_seniority_pipeline(
            DummyClassifier(strategy="most_frequent")
        ),
        "logistic_balanced": lambda: _make_seniority_pipeline(
            LogisticRegression(
                max_iter=1000,
                C=1.5,
                class_weight="balanced",
                solver="lbfgs",
                random_state=random_state,
            )
        ),
        "linear_svc_calibrated": lambda: _make_seniority_pipeline(
            CalibratedClassifierCV(
                LinearSVC(C=0.5, class_weight="balanced", max_iter=3000, random_state=random_state),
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
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            )
        ),
    }

    results: dict[str, dict[str, float]] = {}
    for name, builder in candidates.items():
        oof_preds = np.empty(len(y_train), dtype=object)
        for tr_idx, va_idx in sgkf.split(X_train, y_train, groups=groups_train):
            pipe = builder()
            pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            oof_preds[va_idx] = pipe.predict(X_train.iloc[va_idx])
        metrics = _eval_cls_metrics(y_train, oof_preds)
        results[name] = metrics
        logger.info("Seniority CV [%s]: %s", name, metrics)
    return results


def _build_estimator_by_name(name: str, seed: int) -> Pipeline:
    if name == "lightgbm_balanced":
        return _make_seniority_pipeline(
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
        )
    if name == "linear_svc_calibrated":
        return _make_seniority_pipeline(
            CalibratedClassifierCV(
                LinearSVC(C=0.5, class_weight="balanced", max_iter=3000, random_state=seed),
                cv=3,
                method="sigmoid",
            )
        )
    return _make_seniority_pipeline(
        LogisticRegression(
            max_iter=1000, C=1.5, class_weight="balanced", solver="lbfgs", random_state=seed
        )
    )


def train_and_evaluate_seniority_model(
    clean_df: pd.DataFrame, settings: AppSettings | None = None
) -> dict[str, Any]:
    """Train, benchmark, run title-masking ablation, and export seniority classifier."""
    cfg = settings or get_settings()
    seed = int(cfg.config["ml"]["random_state"])

    lvl_df = clean_df[clean_df["job_level_clean"].notna()].copy().reset_index(drop=True)
    if len(lvl_df) < 100:
        raise ValueError(f"Insufficient labeled seniority rows ({len(lvl_df)}).")

    X_full = build_feature_dataframe(lvl_df, mask_seniority=False)
    X_masked = build_feature_dataframe(lvl_df, mask_seniority=True)
    y_all = lvl_df["job_level_clean"].astype(str).to_numpy()
    groups_all = lvl_df["company_name"].fillna("Unknown").astype(str)

    # First fold of StratifiedGroupKFold(5) creates a leak-free 80/20 company-grouped test split
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, test_idx = next(outer.split(X_full, y_all, groups=groups_all))

    X_train, X_test = X_full.iloc[train_idx], X_full.iloc[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    groups_train = groups_all.iloc[train_idx]

    logger.info(
        "Seniority split (StratifiedGroupKFold): train=%d (%d companies), test=%d (%d companies)",
        len(X_train),
        groups_train.nunique(),
        len(X_test),
        groups_all.iloc[test_idx].nunique(),
    )

    cv_scores = _evaluate_grouped_cv(X_train, y_train, groups_train, n_splits=4, random_state=seed)
    best_name = max(cv_scores, key=lambda k: cv_scores[k]["macro_f1"])
    final_pipe = _build_estimator_by_name(best_name, seed)
    final_pipe.fit(X_train, y_train)

    y_pred = final_pipe.predict(X_test)
    test_metrics = _eval_cls_metrics(y_test, y_pred)
    labels_present = [c for c in SENIORITY_CLASSES if c in set(y_all)]
    cls_rep = classification_report(
        y_test, y_pred, labels=labels_present, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=labels_present).tolist()

    # Title-keyword-masking ablation (same split, same winner architecture)
    ablation_pipe = _build_estimator_by_name(best_name, seed)
    ablation_pipe.fit(X_masked.iloc[train_idx], y_train)
    ablation_pred = ablation_pipe.predict(X_masked.iloc[test_idx])
    ablation_metrics = _eval_cls_metrics(y_test, ablation_pred)

    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = cfg.models_dir / "level_pipeline.joblib"
    bundle = {
        "pipeline": final_pipe,
        "model_name": best_name,
        "classes": list(final_pipe.classes_),
    }
    joblib.dump(bundle, artifact_path, compress=3)
    logger.info("Saved seniority model bundle to %s (test=%s)", artifact_path, test_metrics)

    return {
        "task": "job_seniority_classification",
        "classes": labels_present,
        "class_distribution_full": {
            str(k): int(v) for k, v in lvl_df["job_level_clean"].value_counts().items()
        },
        "split_strategy": "StratifiedGroupKFold(5) 80/20 + 4-fold inner CV on company_name",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "selected_model": best_name,
        "cv_comparison": cv_scores,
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
        "artifact_path": str(artifact_path.name),
    }


def load_seniority_bundle(models_dir: Path) -> dict[str, Any]:
    """Load persisted seniority classification bundle."""
    return joblib.load(models_dir / "level_pipeline.joblib")


def predict_seniority(
    bundle: dict[str, Any],
    *,
    title: str,
    skills: list[str] | str = "",
    description: str = "",
    work_model: str | None = None,
    employment_type: str | None = None,
    country: str | None = None,
    ats_name: str | None = None,
) -> dict[str, Any]:
    """Predict seniority tier and per-class probability distribution."""
    frame = prepare_inference_frame(
        title=title,
        skills=skills,
        description=description,
        work_model=work_model,
        employment_type=employment_type,
        country=country,
        ats_name=ats_name,
    )
    pipe = bundle["pipeline"]
    pred_label = str(pipe.predict(frame)[0])
    probs_dict: dict[str, float] = {}
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba(frame)[0]
        probs_dict = {
            str(cls): round(float(p), 4)
            for cls, p in sorted(zip(pipe.classes_, probs, strict=False), key=lambda kv: -kv[1])
        }
    return {
        "predicted_level": pred_label,
        "probabilities": probs_dict,
        "model_name": bundle.get("model_name", "unknown"),
    }
