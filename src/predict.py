"""Prediction, concept-based red-flag scoring, and explainability helpers for JobShield."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.concepts import (
    classify_payment_demand,
    compute_trust_signals,
    detect_bait_and_pressure,
    detect_chat_only_interview,
    detect_identity_before_interview,
    detect_sensitive_data_request,
    detect_shortened_link,
    detect_unsolicited_outreach,
    detect_whatsapp_telegram_channel,
    has_free_personal_email,
    split_sentences,
)
from src.preprocess import (
    MODEL_FEATURE_COLS,
    build_feature_dataframe,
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
CACHE_VERSION = "2026-12-26-v3"
VALID_RISK_LEVELS: tuple[str, str, str] = ("Low Risk", "Borderline", "High Risk")

_SHORT_DESCRIPTION_LENGTH = 200

_METADATA_FLAG_WEIGHTS: dict[str, int] = {
    "company_profile": 5,
    "has_company_logo": 5,
    "has_questions": 5,
}


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output returned to the JobShield UI."""

    is_fake: bool = False
    label: str = "Likely Genuine Offer"
    risk_level: str = "Low Risk"
    fake_probability: float = 0.0
    real_probability: float = 1.0
    cleaned_preview: str = ""
    red_flags: list[str] = field(default_factory=list)
    top_suspicious_terms: list[tuple[str, float]] = field(default_factory=list)
    top_genuine_terms: list[tuple[str, float]] = field(default_factory=list)
    red_flag_details: list[tuple[str, int]] = field(default_factory=list)
    red_flag_score: int = 0
    risk_score: int = 0
    trust_signals: list[str] = field(default_factory=list)


@lru_cache(maxsize=4)
def load_pipeline(
    pipeline_path: Path = PIPELINE_PATH,
    cache_version: str = CACHE_VERSION,
) -> Pipeline:
    """Load and cache the trained TF-IDF + classifier pipeline (versioned)."""
    _ = cache_version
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


def evaluate_red_flags(
    raw_text: str,
    *,
    description: str | None = None,
    has_company_logo: bool | None = None,
    has_questions: bool | None = None,
    company_profile: str = "",
) -> tuple[list[tuple[str, int]], int]:
    """Identify concept-based weighted scam signals and compute 0-100 flag score."""
    sentences = split_sentences(raw_text)
    details: list[tuple[str, int]] = []

    if classify_payment_demand(sentences) != "none":
        details.append(("Payment demand or upfront fee/deposit request", 30))
    if detect_sensitive_data_request(sentences, raw_text):
        details.append(("Requests sensitive OTP, bank, Aadhaar/PAN, or passport data", 30))
    if detect_whatsapp_telegram_channel(sentences, raw_text):
        details.append(("Directs applicants to WhatsApp or Telegram for recruiting", 20))
    if has_free_personal_email(raw_text):
        details.append(("Uses a free personal email domain for hiring contact", 15))
    if detect_bait_and_pressure(sentences):
        details.append(("Bait or pressure (lucky draw, unrealistic daily pay, no interview, or urgency)", 20))
    if detect_shortened_link(raw_text):
        details.append(("Contains shortened or obfuscated tracking links", 15))
    if detect_identity_before_interview(sentences):
        details.append(
            (
                "Requests personal identity details (ID copy, DOB, home address, or passport) before any interview",
                25,
            )
        )
    if detect_chat_only_interview(raw_text):
        details.append(
            (
                "Conducts interview or hiring only through WhatsApp, Telegram, or text chat",
                20,
            )
        )
    if detect_unsolicited_outreach(raw_text, company_profile=company_profile):
        details.append(
            (
                "Unsolicited profile-found outreach with very high USD pay or remote role lacking company name",
                15,
            )
        )

    effective_desc = raw_text if description is None else description
    if not company_profile.strip() and len(effective_desc.strip()) < _SHORT_DESCRIPTION_LENGTH:
        details.append(
            (
                "No company profile/background provided with a short description",
                _METADATA_FLAG_WEIGHTS["company_profile"],
            )
        )
    if has_company_logo is False:
        details.append(
            (
                "Posting does not include a company logo",
                _METADATA_FLAG_WEIGHTS["has_company_logo"],
            )
        )
    if has_questions is False:
        details.append(
            (
                "No screening questions included in the application",
                _METADATA_FLAG_WEIGHTS["has_questions"],
            )
        )

    positive_sum = sum(weight for _, weight in details)
    _, trust_reduction = compute_trust_signals(raw_text)
    net_score = max(0, min(100, positive_sum - trust_reduction))
    return details, net_score


def detect_red_flags(
    raw_text: str,
    *,
    description: str | None = None,
    has_company_logo: bool | None = None,
    has_questions: bool | None = None,
    company_profile: str = "",
) -> list[str]:
    """Return human-readable red-flag warning messages."""
    details, _ = evaluate_red_flags(
        raw_text,
        description=description,
        has_company_logo=has_company_logo,
        has_questions=has_questions,
        company_profile=company_profile,
    )
    return [message for message, _ in details]


def compute_risk_score(fake_probability: float, red_flag_score: float) -> int:
    """Combine ML fake probability (0-1) and red-flag score (0-100) into a 0-100 Risk Score."""
    ml_component = min(max(fake_probability, 0.0), 1.0) * 100.0
    flag_component = min(max(float(red_flag_score), 0.0), 100.0)
    combined = round(0.65 * ml_component + 0.35 * flag_component)
    return int(min(max(combined, 0), 100))


def classify_risk_level(
    score: float,
    *,
    has_payment_or_sensitive: bool = False,
    has_weak_payment: bool = False,
    has_trust_signal: bool = False,
    is_fake: bool = False,
) -> str:
    """Map risk score + severity/ML signals to Low Risk, Borderline, or High Risk."""
    normalized = score * 100.0 if isinstance(score, float) and 0.0 < score <= 1.0 else float(score)
    if has_payment_or_sensitive or normalized >= 50.0:
        return "High Risk"
    if has_weak_payment and has_trust_signal:
        return "Borderline"
    if has_weak_payment or normalized >= 35.0 or is_fake:
        return "Borderline"
    return "Low Risk"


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
    """Classify a job or internship posting and return risk score, probabilities, and signals."""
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
    if not combined_raw.strip():
        return PredictionResult()

    feature_df = build_feature_dataframe(pd.DataFrame([record]))
    cleaned = str(feature_df["cleaned_text"].iloc[0])

    fake_prob = 0.0
    real_prob = 1.0
    is_fake = False
    suspicious_terms: list[tuple[str, float]] = []
    genuine_terms: list[tuple[str, float]] = []

    if cleaned:
        try:
            pipeline = load_pipeline(pipeline_path, CACHE_VERSION)
            if "features" in pipeline.named_steps:
                probs = pipeline.predict_proba(feature_df[list(MODEL_FEATURE_COLS)])[0]
            else:
                probs = pipeline.predict_proba([cleaned])[0]

            real_prob = float(probs[0])
            fake_prob = float(probs[1])
            threshold = get_decision_threshold(pipeline_path)
            is_fake = fake_prob >= threshold
            suspicious_terms, genuine_terms = _extract_top_terms(pipeline, cleaned)
        except Exception:
            # Rule-based fallback if model loading or inference fails unexpectedly.
            fake_prob = 0.0
            real_prob = 1.0
            is_fake = False
            suspicious_terms = []
            genuine_terms = []

    red_flag_details, red_flag_score = evaluate_red_flags(
        combined_raw,
        description=description,
        has_company_logo=has_company_logo,
        has_questions=has_questions,
        company_profile=company_profile,
    )
    trust_signals, _ = compute_trust_signals(combined_raw)
    sentences = split_sentences(combined_raw)
    payment_strength = classify_payment_demand(sentences)
    sensitive_requested = detect_sensitive_data_request(sentences, combined_raw)
    has_strong_payment_or_sensitive = (payment_strength == "strong") or sensitive_requested
    red_flags = [message for message, _ in red_flag_details]
    risk_score = compute_risk_score(fake_prob, red_flag_score)
    risk_level = classify_risk_level(
        risk_score,
        has_payment_or_sensitive=has_strong_payment_or_sensitive,
        has_weak_payment=(payment_strength == "weak"),
        has_trust_signal=bool(trust_signals),
        is_fake=is_fake,
    )

    if risk_level == "High Risk":
        label = "Fake / Suspicious Offer" if is_fake else "High Risk Signals Detected"
    elif risk_level == "Borderline":
        label = "Verify before you trust"
    else:
        label = "Likely Genuine Offer"

    return PredictionResult(
        is_fake=bool(is_fake),
        label=label,
        risk_level=risk_level,
        fake_probability=float(fake_prob),
        real_probability=float(real_prob),
        cleaned_preview=cleaned[:350],
        red_flags=list(red_flags),
        top_suspicious_terms=list(suspicious_terms),
        top_genuine_terms=list(genuine_terms),
        red_flag_details=list(red_flag_details),
        red_flag_score=int(red_flag_score),
        risk_score=int(risk_score),
        trust_signals=list(trust_signals),
    )
