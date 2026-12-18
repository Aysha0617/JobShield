"""Model training, evaluation, and artifact saving pipeline for JobShield."""

from __future__ import annotations

import html
import json
import re
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.preprocess import preprocess_dataframe

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
RAW_DATA_PATH = RAW_DATA_DIR / "fake_job_postings.csv"
RAW_DATA_CANDIDATES: tuple[Path, ...] = (
    RAW_DATA_DIR / "fake_job_postings.csv",
    RAW_DATA_DIR / "fake_job_postings.csv.xlsx",
    RAW_DATA_DIR / "fake_job_postings.xlsx",
)
PROCESSED_DATA_PATH = ROOT_DIR / "data" / "processed" / "cleaned_jobs.csv"
MODEL_DIR = ROOT_DIR / "models"
PIPELINE_PATH = MODEL_DIR / "jobshield_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
BASELINE_METRICS_PATH = MODEL_DIR / "metrics_baseline.json"

_DEDUP_CLEAN_RE = re.compile(r"[^a-z0-9]+")


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Create candidate TF-IDF + classifier pipelines for comparison."""
    vectorizer_params: dict[str, Any] = {
        "max_features": 25000,
        "ngram_range": (1, 2),
        "sublinear_tf": True,
        "min_df": 2,
    }

    return {
        "Logistic Regression (Balanced)": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer_params)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        C=2.0,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Calibrated LinearSVC (Balanced)": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer_params)),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(class_weight="balanced", random_state=42),
                        cv=3,
                        method="sigmoid",
                    ),
                ),
            ]
        ),
        "Multinomial Naive Bayes": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer_params)),
                ("clf", MultinomialNB(alpha=0.5)),
            ]
        ),
    }


def _normalize_for_dedup(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = html.unescape(str(value)).lower().strip()
    return _DEDUP_CLEAN_RE.sub(" ", text).strip()


def deduplicate_postings(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove exact and near-duplicate postings based on normalized title + description."""
    working = df.copy()
    working["_dedup_title"] = working["title"].map(_normalize_for_dedup)
    working["_dedup_desc"] = working["description"].map(_normalize_for_dedup)

    before_count = len(working)
    deduped = working.drop_duplicates(
        subset=["_dedup_title", "_dedup_desc"], keep="first"
    ).drop(columns=["_dedup_title", "_dedup_desc"])
    removed_count = before_count - len(deduped)
    return deduped.reset_index(drop=True), removed_count


def run_cross_validation(
    pipeline: Pipeline,
    x_train: pd.Series,
    y_train: pd.Series,
    n_splits: int = 5,
) -> dict[str, float]:
    """Run StratifiedKFold cross-validation and return mean/std metrics."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_validate(
        pipeline,
        x_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "precision_fake": "precision",
            "recall_fake": "recall",
            "f1_fake": "f1",
            "roc_auc": "roc_auc",
        },
        n_jobs=1,
    )
    return {
        "cv_accuracy_mean": round(float(np.mean(scores["test_accuracy"])), 4),
        "cv_precision_fake_mean": round(float(np.mean(scores["test_precision_fake"])), 4),
        "cv_precision_fake_std": round(float(np.std(scores["test_precision_fake"])), 4),
        "cv_recall_fake_mean": round(float(np.mean(scores["test_recall_fake"])), 4),
        "cv_recall_fake_std": round(float(np.std(scores["test_recall_fake"])), 4),
        "cv_f1_fake_mean": round(float(np.mean(scores["test_f1_fake"])), 4),
        "cv_f1_fake_std": round(float(np.std(scores["test_f1_fake"])), 4),
        "cv_roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
    }


def evaluate_pipeline(
    pipeline: Pipeline,
    x_test: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Evaluate a trained pipeline on the held-out test set."""
    y_pred = pipeline.predict(x_test)
    y_prob = pipeline.predict_proba(x_test)[:, 1]

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_fake": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall_fake": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_fake": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=["Real (0)", "Fake (1)"],
            output_dict=True,
            zero_division=0,
        ),
    }


def resolve_raw_data_path(raw_data_path: Path | None = None) -> Path:
    """Locate the raw dataset file (.csv or .xlsx) inside data/raw/."""
    if raw_data_path is not None and raw_data_path.exists():
        return raw_data_path
    for candidate in RAW_DATA_CANDIDATES:
        if candidate.exists():
            return candidate
    if RAW_DATA_DIR.exists():
        for pattern in ("*.csv", "*.xlsx"):
            matches = sorted(RAW_DATA_DIR.glob(pattern))
            if matches:
                return matches[0]
    expected = raw_data_path or RAW_DATA_PATH
    raise FileNotFoundError(f"Dataset not found at {expected}")


def load_raw_dataset(path: Path) -> pd.DataFrame:
    """Load the raw dataset from CSV or Excel format."""
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def backup_baseline_metrics(
    metrics_path: Path = METRICS_PATH,
    baseline_path: Path = BASELINE_METRICS_PATH,
) -> None:
    """Save existing metrics.json as metrics_baseline.json if not already backed up."""
    if metrics_path.exists() and not baseline_path.exists():
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(metrics_path, baseline_path)
        print(f"Backed up previous metrics to {baseline_path}")


def train_and_save(
    raw_data_path: Path | None = None,
    processed_data_path: Path = PROCESSED_DATA_PATH,
    pipeline_path: Path = PIPELINE_PATH,
    metrics_path: Path = METRICS_PATH,
    baseline_metrics_path: Path = BASELINE_METRICS_PATH,
) -> dict[str, Any]:
    """Load dataset, deduplicate, preprocess text, run 5-fold CV, and save best pipeline."""
    backup_baseline_metrics(metrics_path, baseline_metrics_path)
    resolved_path = resolve_raw_data_path(raw_data_path)

    print(f"Loading raw dataset from {resolved_path}...")
    raw_df = load_raw_dataset(resolved_path)
    raw_row_count = int(len(raw_df))

    dedup_df, duplicates_removed = deduplicate_postings(raw_df)
    print(
        f"Removed {duplicates_removed} exact/near-duplicate postings "
        f"({raw_row_count} -> {len(dedup_df)} rows)."
    )

    print("Preprocessing text fields with NLTK...")
    processed_df = preprocess_dataframe(dedup_df)
    processed_df = processed_df[processed_df["cleaned_text"].str.len() > 0].copy()

    processed_data_path.parent.mkdir(parents=True, exist_ok=True)
    processed_df[["job_id", "cleaned_text", "fraudulent"]].to_csv(
        processed_data_path, index=False
    )
    print(f"Saved processed dataset ({len(processed_df)} rows) to {processed_data_path}")

    x = processed_df["cleaned_text"]
    y = processed_df["fraudulent"].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = build_candidate_pipelines()
    comparison: dict[str, dict[str, Any]] = {}
    best_name = ""
    best_pipeline: Pipeline | None = None
    best_cv_f1 = -1.0

    for name, pipeline in candidates.items():
        print(f"Running 5-fold StratifiedKFold CV for {name}...")
        cv_metrics = run_cross_validation(pipeline, x_train, y_train, n_splits=5)

        print(f"Fitting {name} on full training split...")
        pipeline.fit(x_train, y_train)
        test_metrics = evaluate_pipeline(pipeline, x_test, y_test)
        combined_metrics = {**cv_metrics, **test_metrics}
        comparison[name] = combined_metrics

        print(
            f"  -> 5-Fold CV Mean | Precision (Fake): {cv_metrics['cv_precision_fake_mean']:.4f} | "
            f"Recall (Fake): {cv_metrics['cv_recall_fake_mean']:.4f} | "
            f"F1 (Fake): {cv_metrics['cv_f1_fake_mean']:.4f}"
        )
        print(
            f"  -> Held-Out Test  | Accuracy: {test_metrics['accuracy']:.4f} | "
            f"Precision: {test_metrics['precision_fake']:.4f} | "
            f"Recall: {test_metrics['recall_fake']:.4f} | "
            f"F1 (Fake): {test_metrics['f1_fake']:.4f} | "
            f"ROC-AUC: {test_metrics['roc_auc']:.4f}"
        )

        if cv_metrics["cv_f1_fake_mean"] > best_cv_f1:
            best_cv_f1 = cv_metrics["cv_f1_fake_mean"]
            best_name = name
            best_pipeline = pipeline

    assert best_pipeline is not None

    pipeline_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, pipeline_path)

    summary = {
        "best_model": best_name,
        "cv_folds": 5,
        "raw_rows": raw_row_count,
        "duplicates_removed": int(duplicates_removed),
        "dataset_rows": int(len(processed_df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "fake_count": int((y == 1).sum()),
        "real_count": int((y == 0).sum()),
        "models": comparison,
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nBest model (by 5-fold CV Fake F1): {best_name} (CV F1 Fake = {best_cv_f1:.4f})")
    print(f"Saved trained pipeline to {pipeline_path}")
    print(f"Saved evaluation metrics to {metrics_path}")
    return summary


if __name__ == "__main__":
    train_and_save()
