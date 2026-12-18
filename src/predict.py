"""Prediction and explainability helper for JobShield."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.preprocess import (
    MODEL_FEATURE_COLS,
    build_feature_dataframe,
    clean_text,
    combine_job_fields,
)

RELATIVE_MODEL_DIR = Path("models")
ROOT_DIR = Path(__file__).resolve().parent.parent
FALLBACK_MODEL_DIR = ROOT_DIR / "models"


def _resolve_model_file(filename: str) -> Path:
    """Resolve a model artifact path relative to cwd first, then repo root."""
    relative_path = RELATIVE_MODEL_DIR / filename
    if relative_path.exists():
        return relative_path
    return FALLBACK_MODEL_DIR / filename


PIPELINE_PATH = _resolve_model_file("jobshield_pipeline.joblib")
METRICS_PATH = _resolve_model_file("metrics.json")

_RED_FLAG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Mentions upfront registration, training, or security fee/deposit",
        re.compile(
            r"\b(registration fee|training fee|security deposit|pay to apply|"
            r"processing fee|refundable deposit|joining fee|kit fee)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Directs applicants to personal chat apps or free webmail",
        re.compile(
            r"\b(whatsapp|telegram)\b|@(gmail|yahoo|hotmail|outlook)\.com\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Uses high-pressure urgency or 'no interview / instant offer' wording",
        re.compile(
            r"\b(urgent hiring|immediate joining|no interview|direct selection|"
            r"limited slots|offer letter today|instant offer|guaranteed job)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Promises unusually easy or daily cash payouts",
        re.compile(
            r"\b(earn daily|daily payout|weekly payout|easy money|"
            r"make money fast|unlimited income|zero experience required)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Requests sensitive identity or banking details upfront",
        re.compile(
            r"\b(aadhaar|aadhar|pan card|bank account|credit card|debit card|"
            r"ssn|social security|otp|pin number)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output returned to the JobShield UI."""

    is_fake: bool
    label: str
    risk_level: str
    fake_probability: float
    real_probability: float
    cleaned_preview: str
    red_flags: list[str]
    top_suspicious_terms: list[tuple[str, float]]
    top_genuine_terms: list[tuple[str, float]]


@lru_cache(maxsize=1)
def load_pipeline(pipeline_path: Path = PIPELINE_PATH) -> Pipeline:
    """Load and cache the trained TF-IDF + classifier pipeline."""
    if not pipeline_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {pipeline_path}. Run `python -m src.train` first."
        )
    return joblib.load(pipeline_path)


def load_metrics(metrics_path: Path = METRICS_PATH) -> dict[str, Any] | None:
    """Load saved evaluation metrics JSON if available."""
    if not metrics_path.exists():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def get_decision_threshold(pipeline_path: Path = PIPELINE_PATH) -> float:
    """Return the CV-tuned decision threshold from metrics.json, or 0.5 as fallback."""
    candidate_metrics = pipeline_path.parent / "metrics.json"
    metrics = load_metrics(candidate_metrics) if candidate_metrics.exists() else load_metrics()
    if metrics and "decision_threshold" in metrics:
        return float(metrics["decision_threshold"])
    return 0.5


def detect_red_flags(
    raw_text: str,
    *,
    has_company_logo: bool | None = None,
    has_questions: bool | None = None,
    company_profile: str = "",
) -> list[str]:
    """Identify common textual and metadata scam indicators."""
    flags = [
        message
        for message, pattern in _RED_FLAG_PATTERNS
        if pattern.search(raw_text)
    ]

    if not company_profile.strip():
        flags.append("No company profile/background provided")
    if has_company_logo is False:
        flags.append("Posting does not include a company logo")
    if has_questions is False:
        flags.append("No screening questions included in the application")

    return flags


def _extract_top_terms(
    pipeline: Pipeline,
    cleaned_text: str,
    top_k: int = 6,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Extract highest-contributing word TF-IDF terms for linear models."""
    features_step = pipeline.named_steps.get("features")
    if features_step is not None and hasattr(features_step, "named_transformers_"):
        tfidf = features_step.named_transformers_.get("word_tfidf")
    else:
        tfidf = pipeline.named_steps.get("tfidf")
    clf = pipeline.named_steps.get("clf")
    if tfidf is None or clf is None:
        return [], []

    coef: np.ndarray | None = None
    if hasattr(clf, "coef_"):
        coef = clf.coef_[0]
    elif hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
        base_coefs = [
            cc.estimator.coef_[0]
            for cc in clf.calibrated_classifiers_
            if hasattr(cc.estimator, "coef_")
        ]
        if base_coefs:
            coef = np.mean(base_coefs, axis=0)

    if coef is None:
        return [], []

    vec = tfidf.transform([cleaned_text])
    feature_names = tfidf.get_feature_names_out()
    word_coef = coef[: len(feature_names)]
    nonzero_indices = vec.nonzero()[1]
    if len(nonzero_indices) == 0:
        return [], []

    contributions = [
        (str(feature_names[idx]), float(vec[0, idx] * word_coef[idx]))
        for idx in nonzero_indices
    ]

    suspicious = sorted(
        [(term, score) for term, score in contributions if score > 0],
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]
    genuine = sorted(
        [(term, abs(score)) for term, score in contributions if score < 0],
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]
    return suspicious, genuine


def classify_risk_level(fake_probability: float) -> str:
    """Map predicted fraud probability to a human-readable risk tier."""
    if fake_probability >= 0.65:
        return "High Risk"
    if fake_probability >= 0.35:
        return "Medium Risk"
    return "Low Risk"


def predict_offer(
    *,
    description: str,
    title: str = "",
    company_profile: str = "",
    requirements: str = "",
    benefits: str = "",
    location: str = "",
    department: str = "",
    salary_range: str = "",
    employment_type: str = "",
    required_experience: str = "",
    required_education: str = "",
    industry: str = "",
    function: str = "",
    has_company_logo: bool | None = None,
    has_questions: bool | None = None,
    telecommuting: bool | None = None,
    pipeline_path: Path = PIPELINE_PATH,
) -> PredictionResult:
    """Classify a job or internship posting and return probabilities plus signals."""
    record = {
        "title": title,
        "location": location,
        "department": department,
        "salary_range": salary_range,
        "company_profile": company_profile,
        "description": description,
        "requirements": requirements,
        "benefits": benefits,
        "employment_type": employment_type,
        "required_experience": required_experience,
        "required_education": required_education,
        "industry": industry,
        "function": function,
        "has_company_logo": has_company_logo,
        "has_questions": has_questions,
        "telecommuting": telecommuting,
    }
    combined_raw = combine_job_fields(record)
    feature_df = build_feature_dataframe(pd.DataFrame([record]))
    cleaned = str(feature_df["cleaned_text"].iloc[0])
    if not cleaned:
        raise ValueError("Please enter enough descriptive text to analyze.")

    pipeline = load_pipeline(pipeline_path)
    if "features" in pipeline.named_steps:
        probs = pipeline.predict_proba(feature_df[list(MODEL_FEATURE_COLS)])[0]
    else:
        probs = pipeline.predict_proba([cleaned])[0]

    real_prob = float(probs[0])
    fake_prob = float(probs[1])
    threshold = get_decision_threshold(pipeline_path)
    is_fake = fake_prob >= threshold

    suspicious_terms, genuine_terms = _extract_top_terms(pipeline, cleaned)
    red_flags = detect_red_flags(
        combined_raw,
        has_company_logo=has_company_logo,
        has_questions=has_questions,
        company_profile=company_profile,
    )

    return PredictionResult(
        is_fake=is_fake,
        label="Fake / Suspicious Offer" if is_fake else "Likely Genuine Offer",
        risk_level=classify_risk_level(fake_prob),
        fake_probability=fake_prob,
        real_probability=real_prob,
        cleaned_preview=cleaned[:350],
        red_flags=red_flags,
        top_suspicious_terms=suspicious_terms,
        top_genuine_terms=genuine_terms,
    )
