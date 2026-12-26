"""Prediction, context-aware weighted red-flag scoring, and explainability helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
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

_SHORT_DESCRIPTION_LENGTH = 200
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_FEE_PATTERN = re.compile(
    r"\b(?:"
    r"registration fee|registration charge|training fee|kit fee|"
    r"security deposit|caution deposit|pay to apply|processing fee|"
    r"documentation fee|portal fee|onboarding fee|refundable deposit|"
    r"joining fee|software login fee|agreement charge|starter fee|munpanam|"
    r"(?:pay|deposit|send|transfer)\s+(?:rs\.?|inr|₹)\s*\d[\d,]*|"
    r"(?:rs\.?|inr|₹)\s*\d[\d,]*\s*(?:deposit|fee|charge|kattunga|kattanum|panna|pannunga)"
    r")\b",
    re.IGNORECASE,
)
_FEE_NEGATION_RE = re.compile(
    r"\b(?:"
    r"no fee|no fees|zero fee|zero fees|without any fee|there is no fee|"
    r"no fee is charged|no registration|registration (?:is )?(?:completely )?free|"
    r"fee edhuvum illa|edhuvum fee illa|fee illa|kattanam edhuvum illa|"
    r"do not pay|don't pay|do not need to pay|never charge|not charge|"
    r"pay panna vendaam|free of cost|completely free"
    r")\b",
    re.IGNORECASE,
)
_COLLEGE_HOSTEL_DEPOSIT_RE = re.compile(
    r"\bhostel\b[^.\n]{0,80}\b(?:college|not to the company|company-ku illa)\b|"
    r"\b(?:college hostel|hostel office)\b",
    re.IGNORECASE,
)

_SENSITIVE_BANK_OTP_RE = re.compile(
    r"\b(aadhaar|aadhar|pan card|bank account|bank details|bank passbook|ifsc|"
    r"credit card|debit card|ssn|social security|otp|pin number)\b",
    re.IGNORECASE,
)
_DEFERRED_ONBOARDING_RE = re.compile(
    r"\b(?:do not send|don't send|not send|on joining|joining day|joining-appo|"
    r"first day|after joining|ippo anuppa vendaam|anuppa vendaam)\b",
    re.IGNORECASE,
)

_WHATSAPP_TELEGRAM_RE = re.compile(
    r"(?:\b(whatsapp|telegram)\b|\bt\.me/\S+)",
    re.IGNORECASE,
)
_OFFICIAL_INTERVIEW_RE = re.compile(
    r"\b(?:office|office-la|in-person|google meet|zoom|video interview|technical interview|at our office)\b",
    re.IGNORECASE,
)
_LOGISTICS_ONLY_RE = re.compile(
    r"\b(?:location|pin|directions|address|schedule|reminder|details)\b",
    re.IGNORECASE,
)
_CHAT_SCAM_ACTION_RE = re.compile(
    r"\b(?:only on whatsapp|whatsapp only|whatsapp text only|whatsapp-la mattum|"
    r"telegram chat|telegram group|join group|join our|channel|task|tasks|"
    r"pay|fee|deposit|upi|gpay|phonepe|paytm|kattunga|kattanum|dm|direct selection|no interview)\b",
    re.IGNORECASE,
)

_FREE_EMAIL_RE = re.compile(
    r"@(gmail|yahoo|hotmail|outlook|rediffmail|protonmail)\.com\b",
    re.IGNORECASE,
)
_GUARANTEED_OFFER_RE = re.compile(
    r"\b(guaranteed job|no interview|interview illa|interview venam|"
    r"direct selection|instant selection|instant offer|"
    r"offer letter today|offer letter within|immediate joining|direct joining)\b",
    re.IGNORECASE,
)
_UNREALISTIC_PAYOUT_RE = re.compile(
    r"\b(earn daily|daily payout|daily payment|weekly payout|"
    r"daily income|easy money|make money fast|unlimited income|"
    r"zero experience required)\b|"
    r"(?:earn|daily|dinamum)\b[^.\n]{0,30}\b(?:rs\.?|inr|₹)\s*[1-9]\d{2,}\b|"
    r"(?:rs\.?|inr|₹)\s*[1-9]\d{2,}\s*(?:per day|daily|/day|per task|sambalam|varum)\b",
    re.IGNORECASE,
)
_SHORT_LINK_RE = re.compile(
    r"\b(?:https?://)?(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|"
    r"rb\.gy|cutt\.ly|shorturl\.at|is\.gd|ow\.ly)/\S+",
    re.IGNORECASE,
)
_IDENTITY_REQUEST_RE = re.compile(
    r"\b(?:"
    r"copy of (?:your )?(?:id|identity|passport|license|aadhaar|pan)"
    r"|id copy|passport(?: copy| scan)?|date of birth|home address"
    r"|full name(?:,| and) (?:home )?address"
    r"|address proof|id proof"
    r"|(?:send|share|submit|provide)\b[^.\n]{0,60}\b(?:date of birth|home address|passport|copy of (?:your )?id)\b"
    r")\b",
    re.IGNORECASE,
)
_IDENTITY_JOINING_SAFE_RE = re.compile(
    r"\b(?:bring|kondu vaanga|on joining|joining day|joining appo|joining-appo|"
    r"first day|after selection|at our office|report (?:at|by|with)|"
    r"documents required on joining|do not send|don't send|not send|"
    r"ippo anuppa vendaam|anuppa vendaam)\b",
    re.IGNORECASE,
)
_IDENTITY_BEFORE_INTERVIEW_RE = re.compile(
    r"\b(?:before (?:any |the )?interview|prior to (?:screening|interview)|"
    r"for contract preparation|contract drafting)\b",
    re.IGNORECASE,
)
_CHAT_ONLY_INTERVIEW_RE = re.compile(
    r"\b(?:"
    r"(?:interview|hiring|screening|selection)\b[^.\n]{0,50}\b(?:whatsapp|telegram|text(?:\s+chat)?\s+only|chat\s+only)\b"
    r"|(?:whatsapp|telegram)\s+(?:text|chat)?\s*only"
    r"|(?:whatsapp|telegram)-la\s+mattum"
    r"|(?:text|chat)[- ]only\s+(?:interview|hiring|screening)"
    r")\b",
    re.IGNORECASE,
)

_UNSOLICITED_PROFILE_RE = re.compile(
    r"\b(?:found|saw|came across|shortlisted|reviewed)\s+your\s+(?:profile|resume|cv)\b",
    re.IGNORECASE,
)
_HIGH_USD_SALARY_RE = re.compile(
    r"(?:\$\s*(?:[2-9],?\d{3}|\d{2,},?\d{3})\b|\b(?:[2-9],?\d{3}|\d{2,},?\d{3})\s*(?:usd|dollars)\b)",
    re.IGNORECASE,
)
_REMOTE_ROLE_RE = re.compile(r"\b(remote|work from home|wfh)\b", re.IGNORECASE)
_NAMED_COMPANY_RE = re.compile(
    r"\b(?:at|with|for|join)\s+[A-Z][A-Za-z0-9&.\- ]+(?:Inc\.?|Ltd\.?|Pvt\.?|LLC|Labs|Systems|Technologies|Solutions|Corp\.?)\b"
)

_METADATA_FLAG_WEIGHTS: dict[str, int] = {
    "company_profile": 5,
    "has_company_logo": 5,
    "has_questions": 5,
}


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
    red_flag_details: list[tuple[str, int]] = field(default_factory=list)
    red_flag_score: int = 0
    risk_score: int = 0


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


def _split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text) if part.strip()]


def _has_fee_demand(sentences: list[str]) -> bool:
    for sent in sentences:
        if not _FEE_PATTERN.search(sent):
            continue
        if _FEE_NEGATION_RE.search(sent) or _COLLEGE_HOSTEL_DEPOSIT_RE.search(sent):
            continue
        return True
    return False


def _has_sensitive_bank_otp_demand(sentences: list[str]) -> bool:
    for sent in sentences:
        if not _SENSITIVE_BANK_OTP_RE.search(sent):
            continue
        if _DEFERRED_ONBOARDING_RE.search(sent):
            continue
        return True
    return False


def _has_whatsapp_telegram_recruiting(sentences: list[str], full_text: str) -> bool:
    has_official_interview = bool(_OFFICIAL_INTERVIEW_RE.search(full_text))
    for sent in sentences:
        if not _WHATSAPP_TELEGRAM_RE.search(sent):
            continue
        if _CHAT_SCAM_ACTION_RE.search(sent):
            return True
        if has_official_interview and _LOGISTICS_ONLY_RE.search(sent):
            continue
        return True
    return False


def _has_identity_request_before_interview(sentences: list[str]) -> bool:
    for sent in sentences:
        if not _IDENTITY_REQUEST_RE.search(sent):
            continue
        if _IDENTITY_JOINING_SAFE_RE.search(sent) and not _IDENTITY_BEFORE_INTERVIEW_RE.search(sent):
            continue
        return True
    return False


def evaluate_red_flags(
    raw_text: str,
    *,
    description: str | None = None,
    has_company_logo: bool | None = None,
    has_questions: bool | None = None,
    company_profile: str = "",
) -> tuple[list[tuple[str, int]], int]:
    """Identify context-aware weighted scam signals and compute 0-100 flag score."""
    sentences = _split_sentences(raw_text)
    details: list[tuple[str, int]] = []

    if _has_fee_demand(sentences):
        details.append(("Mentions upfront registration, training, or security fee/deposit", 30))
    if _has_sensitive_bank_otp_demand(sentences):
        details.append(("Requests OTP, sensitive identity, or bank/card details upfront", 30))
    if _has_whatsapp_telegram_recruiting(sentences, raw_text):
        details.append(("Directs applicants to WhatsApp or Telegram for recruiting", 20))
    if _FREE_EMAIL_RE.search(raw_text):
        details.append(("Uses a free personal email domain for hiring contact", 15))
    if _GUARANTEED_OFFER_RE.search(raw_text):
        details.append(("Promises a guaranteed job, no interview, or instant offer", 20))
    if _UNREALISTIC_PAYOUT_RE.search(raw_text):
        details.append(("Promises unrealistic salary or unusually easy daily payouts", 20))
    if _SHORT_LINK_RE.search(raw_text):
        details.append(("Contains shortened or obfuscated tracking links", 15))
    if _has_identity_request_before_interview(sentences):
        details.append(
            (
                "Requests personal identity details (ID copy, DOB, home address, or passport) before any interview",
                25,
            )
        )
    if _CHAT_ONLY_INTERVIEW_RE.search(raw_text):
        details.append(
            (
                "Conducts interview or hiring only through WhatsApp, Telegram, or text chat",
                20,
            )
        )

    if _UNSOLICITED_PROFILE_RE.search(raw_text) and (
        _HIGH_USD_SALARY_RE.search(raw_text)
        or (
            _REMOTE_ROLE_RE.search(raw_text)
            and not company_profile.strip()
            and not _NAMED_COMPANY_RE.search(raw_text)
        )
    ):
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

    capped_score = min(100, sum(weight for _, weight in details))
    return details, capped_score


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


def classify_risk_level(score: float) -> str:
    """Map either a 0-100 risk score or a 0-1 probability to Low/Medium/High Risk."""
    normalized = score * 100.0 if isinstance(score, float) and 0.0 < score <= 1.0 else float(score)
    if normalized >= 65.0:
        return "High Risk"
    if normalized >= 35.0:
        return "Medium Risk"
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
    red_flag_details, red_flag_score = evaluate_red_flags(
        combined_raw,
        description=description,
        has_company_logo=has_company_logo,
        has_questions=has_questions,
        company_profile=company_profile,
    )
    red_flags = [message for message, _ in red_flag_details]
    risk_score = compute_risk_score(fake_prob, red_flag_score)
    risk_level = classify_risk_level(risk_score)

    return PredictionResult(
        is_fake=is_fake,
        label="Fake / Suspicious Offer" if is_fake else "Likely Genuine Offer",
        risk_level=risk_level,
        fake_probability=fake_prob,
        real_probability=real_prob,
        cleaned_preview=cleaned[:350],
        red_flags=red_flags,
        top_suspicious_terms=suspicious_terms,
        top_genuine_terms=genuine_terms,
        red_flag_details=red_flag_details,
        red_flag_score=red_flag_score,
        risk_score=risk_score,
    )
