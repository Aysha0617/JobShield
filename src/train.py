"""Model training, CV threshold tuning, evaluation, and artifact saving for JobShield."""

from __future__ import annotations

import html
import json
import re
import shutil
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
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
from sklearn.model_selection import GroupKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC

from src.preprocess import (
    MODEL_FEATURE_COLS,
    NUMERIC_FEATURES,
    build_feature_dataframe,
    preprocess_dataframe,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
RAW_DATA_PATH = RAW_DATA_DIR / "fake_job_postings.csv"
INDIAN_DATA_PATH = RAW_DATA_DIR / "indian_scams.csv"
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


def _build_feature_transformer(*, include_char_ngrams: bool = True) -> ColumnTransformer:
    """Create a ColumnTransformer combining word TF-IDF, char_wb TF-IDF, and structured + concept features."""
    transformers: list[tuple[str, Any, Any]] = [
        (
            "word_tfidf",
            TfidfVectorizer(
                max_features=25000,
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=2,
            ),
            "cleaned_text",
        ),
    ]
    if include_char_ngrams:
        transformers.append(
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    max_features=20000,
                    sublinear_tf=True,
                    min_df=4,
                ),
                "cleaned_text",
            )
        )
    transformers.append(("num", MaxAbsScaler(), list(NUMERIC_FEATURES)))
    return ColumnTransformer(transformers=transformers)


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Create candidate ColumnTransformer + classifier pipelines for comparison."""
    return {
        "Calibrated LinearSVC (Word + Char_wb + Concepts)": Pipeline(
            [
                ("features", _build_feature_transformer(include_char_ngrams=True)),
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
        "Logistic Regression (Word + Char_wb + Concepts)": Pipeline(
            [
                ("features", _build_feature_transformer(include_char_ngrams=True)),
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
        "Random Forest (Word + Char_wb + Concepts)": Pipeline(
            [
                ("features", _build_feature_transformer(include_char_ngrams=True)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=40,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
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


def tune_threshold_cv(
    y_true: pd.Series,
    oof_probs: np.ndarray,
    *,
    min_precision: float = 0.85,
    precision_mask: np.ndarray | None = None,
) -> float:
    """Tune classification threshold on CV out-of-fold probabilities only."""
    best_recall_candidate: tuple[float, float, float] | None = None
    best_f1_fallback: tuple[float, float] | None = None

    y_arr = y_true.to_numpy()
    p_true = y_arr[precision_mask] if precision_mask is not None else y_arr
    p_probs = oof_probs[precision_mask] if precision_mask is not None else oof_probs

    for threshold in np.arange(0.05, 0.96, 0.01):
        pred = (oof_probs >= threshold).astype(int)
        recall = recall_score(y_arr, pred, zero_division=0)
        f1 = f1_score(y_arr, pred, zero_division=0)

        p_pred = (p_probs >= threshold).astype(int)
        precision = precision_score(p_true, p_pred, zero_division=0)

        if best_f1_fallback is None or f1 > best_f1_fallback[1]:
            best_f1_fallback = (float(round(threshold, 2)), float(f1))

        if precision >= min_precision:
            if (
                best_recall_candidate is None
                or recall > best_recall_candidate[1]
                or (
                    np.isclose(recall, best_recall_candidate[1])
                    and f1 > best_recall_candidate[2]
                )
            ):
                best_recall_candidate = (
                    float(round(threshold, 2)),
                    float(recall),
                    float(f1),
                )

    if best_recall_candidate is not None:
        return best_recall_candidate[0]
    assert best_f1_fallback is not None
    return best_f1_fallback[0]


def run_cross_validation_with_tuning(
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    groups: pd.Series | np.ndarray,
    n_splits: int = 5,
    min_precision: float = 0.85,
    precision_mask: np.ndarray | None = None,
) -> tuple[float, dict[str, float]]:
    """Run 5-fold GroupKFold CV, tune threshold on OOF predictions, and compute CV metrics."""
    cv = GroupKFold(n_splits=n_splits)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        oof_probs = cross_val_predict(
            pipeline,
            x_train,
            y_train,
            groups=groups,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]

    threshold = tune_threshold_cv(
        y_train,
        oof_probs,
        min_precision=min_precision,
        precision_mask=precision_mask,
    )

    fold_accs: list[float] = []
    fold_precisions: list[float] = []
    fold_recalls: list[float] = []
    fold_f1s: list[float] = []
    fold_aucs: list[float] = []

    y_arr = y_true_arr = y_train.to_numpy()
    for _, val_idx in cv.split(x_train, y_true_arr, groups=groups):
        val_true = y_arr[val_idx]
        val_prob = oof_probs[val_idx]
        val_pred = (val_prob >= threshold).astype(int)
        fold_accs.append(float(accuracy_score(val_true, val_pred)))
        fold_precisions.append(float(precision_score(val_true, val_pred, zero_division=0)))
        fold_recalls.append(float(recall_score(val_true, val_pred, zero_division=0)))
        fold_f1s.append(float(f1_score(val_true, val_pred, zero_division=0)))
        fold_aucs.append(float(roc_auc_score(val_true, val_prob)))

    return threshold, {
        "decision_threshold": threshold,
        "cv_accuracy_mean": round(float(np.mean(fold_accs)), 4),
        "cv_precision_fake_mean": round(float(np.mean(fold_precisions)), 4),
        "cv_precision_fake_std": round(float(np.std(fold_precisions)), 4),
        "cv_recall_fake_mean": round(float(np.mean(fold_recalls)), 4),
        "cv_recall_fake_std": round(float(np.std(fold_recalls)), 4),
        "cv_f1_fake_mean": round(float(np.mean(fold_f1s)), 4),
        "cv_f1_fake_std": round(float(np.std(fold_f1s)), 4),
        "cv_roc_auc_mean": round(float(np.mean(fold_aucs)), 4),
    }


def evaluate_pipeline(
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate a trained pipeline on the held-out test set at `threshold`."""
    y_prob = pipeline.predict_proba(x_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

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
    """Locate the primary raw dataset file (.csv or .xlsx) inside data/raw/."""
    if raw_data_path is not None and raw_data_path.exists():
        return raw_data_path
    for candidate in RAW_DATA_CANDIDATES:
        if candidate.exists():
            return candidate
    if RAW_DATA_DIR.exists():
        for pattern in ("*.csv", "*.xlsx"):
            matches = [
                p for p in sorted(RAW_DATA_DIR.glob(pattern))
                if p.name != INDIAN_DATA_PATH.name
            ]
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
    """Save existing metrics.json as metrics_baseline.json only if not already present."""
    if metrics_path.exists() and not baseline_path.exists():
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(metrics_path, baseline_path)
        print(f"Backed up previous metrics to {baseline_path}")


def _split_source_stratified(
    feature_df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split each data source 80/20 stratified so source subsets stay comparable."""
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    y_train_parts: list[pd.Series] = []
    y_test_parts: list[pd.Series] = []
    train_source_parts: list[pd.Series] = []
    test_source_parts: list[pd.Series] = []

    for source_name, group in feature_df.groupby("source", sort=False):
        x_part = group[list(MODEL_FEATURE_COLS)]
        y_part = group["fraudulent"].astype(int)
        x_tr, x_te, y_tr, y_te = train_test_split(
            x_part, y_part, test_size=test_size, random_state=random_state, stratify=y_part
        )
        train_parts.append(x_tr)
        test_parts.append(x_te)
        y_train_parts.append(y_tr)
        y_test_parts.append(y_te)
        train_source_parts.append(pd.Series(source_name, index=x_tr.index))
        test_source_parts.append(pd.Series(source_name, index=x_te.index))

    return (
        pd.concat(train_parts, axis=0),
        pd.concat(test_parts, axis=0),
        pd.concat(y_train_parts, axis=0),
        pd.concat(y_test_parts, axis=0),
        pd.concat(train_source_parts, axis=0),
        pd.concat(test_source_parts, axis=0),
    )


def train_and_save(
    raw_data_path: Path | None = None,
    indian_data_path: Path | None = INDIAN_DATA_PATH,
    processed_data_path: Path = PROCESSED_DATA_PATH,
    pipeline_path: Path = PIPELINE_PATH,
    metrics_path: Path = METRICS_PATH,
    baseline_metrics_path: Path = BASELINE_METRICS_PATH,
) -> dict[str, Any]:
    """Load datasets, deduplicate, merge sources, tune threshold via 5-fold CV, and save."""
    backup_baseline_metrics(metrics_path, baseline_metrics_path)
    resolved_path = resolve_raw_data_path(raw_data_path)

    print(f"Loading original dataset from {resolved_path}...")
    orig_raw_df = load_raw_dataset(resolved_path)
    if "source" not in orig_raw_df.columns:
        orig_raw_df["source"] = "original"
    orig_raw_count = int(len(orig_raw_df))
    orig_dedup_df, orig_dups_removed = deduplicate_postings(orig_raw_df)
    print(
        f"Original dataset deduplicated: {orig_raw_count} -> {len(orig_dedup_df)} rows "
        f"({orig_dups_removed} duplicates removed)."
    )

    source_frames = [orig_dedup_df]
    indian_raw_count = 0
    indian_dups_removed = 0
    if indian_data_path is not None and indian_data_path.exists():
        print(f"Loading Indian dataset from {indian_data_path}...")
        indian_raw_df = load_raw_dataset(indian_data_path)
        if "source" not in indian_raw_df.columns:
            indian_raw_df["source"] = "indian_scams"
        indian_raw_count = int(len(indian_raw_df))
        indian_dedup_df, indian_dups_removed = deduplicate_postings(indian_raw_df)
        print(
            f"Indian dataset deduplicated: {indian_raw_count} -> {len(indian_dedup_df)} rows "
            f"({indian_dups_removed} duplicates removed)."
        )
        source_frames.append(indian_dedup_df)

    merged_df = pd.concat(source_frames, ignore_index=True)
    raw_row_count = orig_raw_count + indian_raw_count
    duplicates_removed = orig_dups_removed + indian_dups_removed

    print("Preprocessing text fields and building structured features...")
    processed_df = preprocess_dataframe(merged_df)
    processed_df = processed_df[processed_df["cleaned_text"].str.len() > 0].copy()
    feature_df = build_feature_dataframe(processed_df)

    processed_data_path.parent.mkdir(parents=True, exist_ok=True)
    processed_df[["job_id", "source", "cleaned_text", "fraudulent"]].to_csv(
        processed_data_path, index=False
    )
    print(f"Saved processed dataset ({len(processed_df)} rows) to {processed_data_path}")

    x_train, x_test, y_train, y_test, train_sources, test_sources = _split_source_stratified(
        feature_df, test_size=0.2, random_state=42
    )
    orig_train_mask = (train_sources == "original").to_numpy()

    # Build GroupKFold groups: synthetic Indian rows grouped strictly by scam_type + style;
    # original rows receive unique per-row group IDs so folds stay stratified across templates.
    train_meta = feature_df.loc[x_train.index]
    scam_types = train_meta["scam_type"].fillna("").astype(str) if "scam_type" in train_meta.columns else pd.Series("", index=x_train.index)
    styles = train_meta["style"].fillna("").astype(str) if "style" in train_meta.columns else pd.Series("", index=x_train.index)
    train_groups = pd.Series(
        [
            f"{st}__{sy}" if (src == "indian_scams" and (st or sy)) else f"orig_{idx}"
            for idx, src, st, sy in zip(x_train.index, train_sources, scam_types, styles)
        ],
        index=x_train.index,
    )
    y = feature_df["fraudulent"].astype(int)

    candidates = build_candidate_pipelines()
    comparison: dict[str, dict[str, Any]] = {}
    best_name = ""
    best_pipeline: Pipeline | None = None
    best_threshold = 0.5
    best_score = (-1.0, -1.0)

    for name, pipeline in candidates.items():
        print(f"Running 5-fold GroupKFold CV + threshold tuning for {name}...")
        threshold, cv_metrics = run_cross_validation_with_tuning(
            pipeline,
            x_train,
            y_train,
            groups=train_groups,
            n_splits=5,
            min_precision=0.85,
            precision_mask=orig_train_mask if orig_train_mask.any() else None,
        )

        print(f"Fitting {name} on full training split (threshold={threshold:.2f})...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline.fit(x_train, y_train)
        test_metrics = evaluate_pipeline(pipeline, x_test, y_test, threshold=threshold)
        combined_metrics = {**cv_metrics, **test_metrics}
        comparison[name] = combined_metrics

        print(
            f"  -> 5-Fold CV Mean (t={threshold:.2f}) | Precision: {cv_metrics['cv_precision_fake_mean']:.4f} | "
            f"Recall: {cv_metrics['cv_recall_fake_mean']:.4f} | "
            f"F1 (Fake): {cv_metrics['cv_f1_fake_mean']:.4f}"
        )
        print(
            f"  -> Combined Test   (t={threshold:.2f}) | Accuracy: {test_metrics['accuracy']:.4f} | "
            f"Precision: {test_metrics['precision_fake']:.4f} | "
            f"Recall: {test_metrics['recall_fake']:.4f} | "
            f"F1 (Fake): {test_metrics['f1_fake']:.4f} | "
            f"ROC-AUC: {test_metrics['roc_auc']:.4f}"
        )

        meets_precision = 1.0 if cv_metrics["cv_precision_fake_mean"] >= 0.85 else 0.0
        candidate_score = (
            meets_precision,
            cv_metrics["cv_f1_fake_mean"],
            cv_metrics["cv_recall_fake_mean"],
        )
        if candidate_score > best_score:
            best_score = candidate_score
            best_name = name
            best_pipeline = pipeline
            best_threshold = threshold

    assert best_pipeline is not None

    orig_mask = test_sources == "original"
    indian_mask = test_sources == "indian_scams"

    original_test_metrics = (
        evaluate_pipeline(
            best_pipeline,
            x_test.loc[orig_mask],
            y_test.loc[orig_mask],
            threshold=best_threshold,
        )
        if orig_mask.any()
        else None
    )
    indian_test_metrics = (
        evaluate_pipeline(
            best_pipeline,
            x_test.loc[indian_mask],
            y_test.loc[indian_mask],
            threshold=best_threshold,
        )
        if indian_mask.any()
        else None
    )

    if original_test_metrics:
        print(
            f"\nOriginal Test Set ({int(orig_mask.sum())} rows) | "
            f"Acc: {original_test_metrics['accuracy']:.4f} | "
            f"Precision: {original_test_metrics['precision_fake']:.4f} | "
            f"Recall: {original_test_metrics['recall_fake']:.4f} | "
            f"F1: {original_test_metrics['f1_fake']:.4f} | "
            f"CM: {original_test_metrics['confusion_matrix']}"
        )
    if indian_test_metrics:
        print(
            f"Indian Test Set   ({int(indian_mask.sum())} rows)   | "
            f"Acc: {indian_test_metrics['accuracy']:.4f} | "
            f"Precision: {indian_test_metrics['precision_fake']:.4f} | "
            f"Recall: {indian_test_metrics['recall_fake']:.4f} | "
            f"F1: {indian_test_metrics['f1_fake']:.4f} | "
            f"CM: {indian_test_metrics['confusion_matrix']}"
        )

    pipeline_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, pipeline_path)

    summary = {
        "best_model": best_name,
        "decision_threshold": best_threshold,
        "cv_folds": 5,
        "raw_rows": raw_row_count,
        "duplicates_removed": int(duplicates_removed),
        "dataset_rows": int(len(processed_df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "fake_count": int((y == 1).sum()),
        "real_count": int((y == 0).sum()),
        "source_counts": {str(k): int(v) for k, v in feature_df["source"].value_counts().items()},
        "original_test_metrics": original_test_metrics,
        "indian_test_metrics": indian_test_metrics,
        "models": comparison,
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\nBest model: {best_name} "
        f"(Threshold = {best_threshold:.2f}, CV F1 Fake = {best_score[1]:.4f}, CV Recall Fake = {best_score[2]:.4f})"
    )
    print(f"Saved trained pipeline to {pipeline_path}")
    print(f"Saved evaluation metrics to {metrics_path}")
    return summary


if __name__ == "__main__":
    train_and_save()
