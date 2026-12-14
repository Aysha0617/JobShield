"""Model training, evaluation, and artifact saving pipeline for JobShield."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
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
from sklearn.model_selection import train_test_split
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


def train_and_save(
    raw_data_path: Path | None = None,
    processed_data_path: Path = PROCESSED_DATA_PATH,
    pipeline_path: Path = PIPELINE_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict[str, Any]:
    """Load dataset, preprocess text, compare models, and persist the best pipeline."""
    resolved_path = resolve_raw_data_path(raw_data_path)

    print(f"Loading raw dataset from {resolved_path}...")
    raw_df = load_raw_dataset(resolved_path)

    print("Preprocessing text fields with NLTK...")
    processed_df = preprocess_dataframe(raw_df)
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
    best_f1 = -1.0

    for name, pipeline in candidates.items():
        print(f"Training {name}...")
        pipeline.fit(x_train, y_train)
        metrics = evaluate_pipeline(pipeline, x_test, y_test)
        comparison[name] = metrics
        print(
            f"  -> Accuracy: {metrics['accuracy']:.4f} | "
            f"Precision: {metrics['precision_fake']:.4f} | "
            f"Recall: {metrics['recall_fake']:.4f} | "
            f"F1 (Fake): {metrics['f1_fake']:.4f} | "
            f"ROC-AUC: {metrics['roc_auc']:.4f}"
        )

        if metrics["f1_fake"] > best_f1:
            best_f1 = metrics["f1_fake"]
            best_name = name
            best_pipeline = pipeline

    assert best_pipeline is not None

    pipeline_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, pipeline_path)

    summary = {
        "best_model": best_name,
        "dataset_rows": int(len(processed_df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "fake_count": int((y == 1).sum()),
        "real_count": int((y == 0).sum()),
        "models": comparison,
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nBest model: {best_name} (F1 Fake = {best_f1:.4f})")
    print(f"Saved trained pipeline to {pipeline_path}")
    print(f"Saved evaluation metrics to {metrics_path}")
    return summary


if __name__ == "__main__":
    train_and_save()
