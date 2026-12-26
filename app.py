"""Streamlit web application for JobShield - Fake Job and Internship Offer Detector."""

from __future__ import annotations

import html
import io
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

import nltk
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from sklearn.metrics import accuracy_score, confusion_matrix

from src.predict import (
    CACHE_VERSION,
    METRICS_PATH,
    PIPELINE_PATH,
    PredictionResult,
    get_decision_threshold,
    load_metrics,
    predict_offer,
)
from src.preprocess import ensure_nltk_resources, get_nltk_diagnostics

st.set_page_config(
    page_title="JobShield - Fake Job & Internship Offer Detector",
    page_icon="🛡️",
    layout="wide",
)

BASELINE_METRICS_PATH = METRICS_PATH.parent / "metrics_baseline.json"

SAMPLE_GENUINE = {
    "title": "Software Engineering Intern (Python & Web)",
    "location": "Bengaluru, India",
    "salary_range": "20000-25000 INR/month",
    "employment_type": "Internship",
    "industry": "Information Technology and Services",
    "company_profile": (
        "Acme Cloud Labs builds developer observability tools used by engineering teams. "
        "Our product engineering group is based in Bengaluru and mentors university interns "
        "each semester on backend APIs and data pipelines."
    ),
    "description": (
        "We are looking for a Software Engineering Intern to join our backend platform team "
        "for a 6-month internship. You will collaborate with senior engineers to build REST APIs "
        "in Python, write unit tests, and improve monitoring dashboards. Candidates will go "
        "through a technical screening call and a coding interview."
    ),
    "requirements": (
        "Pursuing a B.Sc./BCA/B.Tech in Computer Science or related field. Familiarity with "
        "Python, Git, SQL, and basic web development concepts."
    ),
    "benefits": "Monthly stipend, mentorship from senior engineers, flexible hybrid schedule.",
    "has_company_logo": "Yes",
    "has_questions": "Yes",
}

SAMPLE_SUSPICIOUS = {
    "title": "URGENT Work From Home Data Entry & Internship - Earn Daily!",
    "location": "Remote",
    "salary_range": "50000-90000",
    "employment_type": "Part-time",
    "industry": "",
    "company_profile": "",
    "description": (
        "Urgent hiring! Immediate joining with no interview and direct selection. "
        "Earn daily payouts up to 3000 INR working 2 hours from home on your mobile phone. "
        "Limited slots left! Send your resume, Aadhaar card copy, and bank account details "
        "on WhatsApp or email hr.fastjobs123@gmail.com. A refundable registration fee and "
        "training kit fee of 999 INR is required to receive your instant offer letter today."
    ),
    "requirements": "Zero experience required. Anyone with a smartphone can apply.",
    "benefits": "Unlimited income, daily payout, guaranteed job.",
    "has_company_logo": "No",
    "has_questions": "No",
}

SAMPLE_TANGLISH = {
    "title": "Veetla Irundhu Part Time Job - Daily Earn Rs 2500",
    "location": "IN, TN, Chennai",
    "salary_range": "25000-50000",
    "employment_type": "Part-time",
    "industry": "Consumer Services",
    "company_profile": "",
    "description": (
        "Urgent velaivaippu! Veetla irundhu mobile phone use panni daily Rs. 2500 earn pannalam. "
        "No interview, direct joining! Registration fee Rs. 599 UPI (hrpay@okaxis) la pay pannittu "
        "screenshot WhatsApp +91 9876543210 ku anupunga. Limited slots only, offer letter today via bit.ly/joboffer99."
    ),
    "requirements": "Tamil & basic English therinja podhum. Smartphone and active UPI ID mandatory.",
    "benefits": "Daily cash payout, veetla irundhe work, guaranteed job.",
    "has_company_logo": "No",
    "has_questions": "No",
}

_EMPTY_FORM = {
    "title": "",
    "location": "",
    "salary_range": "",
    "employment_type": "",
    "industry": "",
    "company_profile": "",
    "description": "",
    "requirements": "",
    "benefits": "",
    "has_company_logo": "Not specified",
    "has_questions": "Not specified",
}

_TRI_STATE_MAP: dict[str, bool | None] = {
    "Not specified": None,
    "Yes": True,
    "No": False,
}

_HIGHLIGHT_PHRASES: tuple[str, ...] = (
    "registration fee",
    "registration charge",
    "training fee",
    "kit fee",
    "security deposit",
    "processing fee",
    "refundable deposit",
    "no interview",
    "direct selection",
    "direct joining",
    "immediate joining",
    "instant offer",
    "offer letter today",
    "guaranteed job",
    "daily payout",
    "earn daily",
    "whatsapp",
    "telegram",
    "aadhaar",
    "pan card",
    "bank account",
    "otp",
    "upi",
    "gpay",
    "phonepe",
    "paytm",
)

_CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .js-hero {
        background: linear-gradient(135deg, #0F1C3F 0%, #132A4A 60%, #0D3B46 100%);
        border: 1px solid rgba(20, 184, 166, 0.35);
        border-radius: 16px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }
    .js-hero-badge {
        display: inline-block;
        background: rgba(20, 184, 166, 0.16);
        color: #5EEAD4;
        border: 1px solid rgba(20, 184, 166, 0.4);
        border-radius: 999px;
        padding: 0.2rem 0.75rem;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.65rem;
    }
    .js-hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }
    .js-hero-sub {
        font-size: 1.05rem;
        color: #CBD5E1;
        margin: 0;
    }
    .js-risk-card {
        background: #13203B;
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        border: 1px solid rgba(148, 163, 184, 0.2);
        margin: 0.75rem 0 1rem 0;
    }
    .js-meter-header {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.55rem;
    }
    .js-meter-score {
        font-size: 1.65rem;
        font-weight: 800;
    }
    .js-meter-track {
        width: 100%;
        height: 14px;
        background: #0B132B;
        border-radius: 999px;
        overflow: hidden;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }
    .js-meter-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.3s ease;
    }
    .js-chip-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin: 0.5rem 0 0.9rem 0;
    }
    .js-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.38rem 0.75rem;
        border-radius: 999px;
        font-size: 0.86rem;
        font-weight: 500;
        line-height: 1.25;
    }
    .js-chip-high {
        background: rgba(239, 68, 68, 0.16);
        color: #FCA5A5;
        border: 1px solid rgba(239, 68, 68, 0.45);
    }
    .js-chip-med {
        background: rgba(245, 158, 11, 0.16);
        color: #FCD34D;
        border: 1px solid rgba(245, 158, 11, 0.45);
    }
    .js-chip-low {
        background: rgba(20, 184, 166, 0.16);
        color: #99F6E4;
        border: 1px solid rgba(20, 184, 166, 0.4);
    }
    .js-chip-weight {
        background: rgba(15, 23, 42, 0.65);
        padding: 0.12rem 0.45rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
    }
    .js-highlight-box {
        background: #0F172A;
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        color: #E2E8F0;
        line-height: 1.65;
        font-size: 0.94rem;
        white-space: pre-wrap;
    }
    mark.js-mark {
        background: rgba(239, 68, 68, 0.28);
        color: #FECACA;
        border-bottom: 2px solid #EF4444;
        padding: 0.05rem 0.28rem;
        border-radius: 4px;
        font-weight: 600;
    }
    .js-action-box {
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin: 0.75rem 0 1rem 0;
        line-height: 1.6;
    }
    .js-action-high {
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(239, 68, 68, 0.45);
    }
    .js-action-med {
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.45);
    }
    .js-action-low {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.45);
    }
    .js-guide-card {
        background: #13203B;
        border: 1px solid rgba(20, 184, 166, 0.25);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
        height: 100%;
    }
    .js-report-box {
        background: linear-gradient(135deg, rgba(20, 184, 166, 0.14), rgba(15, 28, 63, 0.9));
        border: 1px solid rgba(20, 184, 166, 0.5);
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        margin-top: 0.75rem;
    }
    .js-footer {
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(148, 163, 184, 0.2);
        text-align: center;
        color: #94A3B8;
        font-size: 0.88rem;
    }
</style>
"""


def _init_form_state() -> None:
    for key, value in _EMPTY_FORM.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "last_uploaded_key" not in st.session_state:
        st.session_state["last_uploaded_key"] = None


def _apply_sample(sample: dict[str, str]) -> None:
    for key, value in sample.items():
        st.session_state[key] = value


def extract_text_from_upload(filename: str, raw_bytes: bytes) -> str:
    """Extract plain text from an uploaded PDF or TXT file safely."""
    if not raw_bytes:
        raise ValueError("The uploaded file is empty. Please upload a non-empty PDF or TXT file.")

    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            if getattr(reader, "is_encrypted", False):
                raise ValueError(
                    "This PDF is password-protected. Please unlock it or paste the text directly."
                )
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            text = "\n\n".join(part for part in pages if part).strip()
        except ValueError:
            raise
        except (PdfReadError, Exception) as exc:
            raise ValueError(
                f"Could not read '{filename}'. It may be corrupted or not a valid PDF."
            ) from exc

        if not text:
            raise ValueError(
                f"No selectable text was found in '{filename}' (it may be a scanned image PDF). Please paste the text manually."
            )
        return text

    if suffix == ".txt":
        for encoding in ("utf-8", "utf-16", "latin-1"):
            try:
                text = raw_bytes.decode(encoding).strip()
                if text:
                    return text
                raise ValueError("The uploaded TXT file contains no readable text.")
            except UnicodeDecodeError:
                continue
        raise ValueError(f"Could not decode '{filename}' as readable plain text.")

    raise ValueError("Unsupported file type. Please upload a .pdf or .txt file.")


def run_batch_check(raw_bytes: bytes) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """Validate and classify a CSV containing a `text` column (and optional `label` column)."""
    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("The uploaded CSV file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError("Could not read this file as a valid CSV.") from exc

    if df.empty or len(df.columns) == 0:
        raise ValueError("The uploaded CSV has no rows to analyze.")

    normalized_cols = {str(c).strip().lower(): c for c in df.columns}
    if "text" not in normalized_cols:
        raise ValueError(
            "Missing required `text` column. Please upload a CSV with a `text` column."
        )
    text_col = normalized_cols["text"]
    id_col = normalized_cols.get("id")
    label_col = normalized_cols.get("label")

    rows: list[dict[str, Any]] = []
    y_true: list[int] = []
    y_pred: list[int] = []

    for idx, row in df.iterrows():
        raw_text = "" if pd.isna(row[text_col]) else str(row[text_col]).strip()
        row_id = row[id_col] if id_col is not None and pd.notna(row[id_col]) else idx + 1
        if not raw_text:
            rows.append(
                {
                    "id": row_id,
                    "text": "",
                    "risk_score": 0,
                    "risk_level": "Invalid / Empty",
                    "ml_probability": 0.0,
                    "red_flags": "Empty text row skipped",
                }
            )
            continue

        res = predict_offer(description=raw_text)
        res_details = getattr(res, "red_flag_details", []) or []
        res_score = int(getattr(res, "risk_score", 0) or 0)
        res_level = _normalize_level(
            getattr(res, "risk_level", "Low Risk"),
            is_fake=bool(getattr(res, "is_fake", False)),
            risk_score=res_score,
        )
        res_prob = float(getattr(res, "fake_probability", 0.0) or 0.0)
        flags_str = "; ".join(f"{m} ({w:+d})" for m, w in res_details) or "None"
        entry: dict[str, Any] = {
            "id": row_id,
            "text": raw_text[:120] + ("..." if len(raw_text) > 120 else ""),
            "risk_score": res_score,
            "risk_level": res_level,
            "ml_probability": round(res_prob, 4),
            "red_flags": flags_str,
        }

        if label_col is not None and pd.notna(row[label_col]):
            try:
                lbl = int(row[label_col])
                if lbl in (0, 1):
                    entry["label"] = lbl
                    y_true.append(lbl)
                    y_pred.append(1 if res_level in {"Borderline", "High Risk"} else 0)
            except (TypeError, ValueError):
                pass
        rows.append(entry)

    result_df = pd.DataFrame(rows)
    eval_summary: dict[str, Any] | None = None
    if y_true:
        eval_summary = {
            "count": len(y_true),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        }
    return result_df, eval_summary


def _normalize_level(
    risk_level: object,
    *,
    is_fake: bool = False,
    risk_score: int = 0,
) -> str:
    """Normalize risk level to Low Risk, Borderline, or High Risk cleanly."""
    level = str(risk_level or "").strip()
    if level == "High Risk" or risk_score >= 50:
        return "High Risk"
    if level == "Borderline" or is_fake or risk_score >= 35:
        return "Borderline"
    return "Low Risk"


def _style_batch_risk_level(val: object) -> str:
    text = str(val)
    if text == "High Risk":
        return "background-color: rgba(239, 68, 68, 0.28); color: #FECACA; font-weight: 700;"
    if text == "Borderline":
        return "background-color: rgba(245, 158, 11, 0.25); color: #FDE68A; font-weight: 700;"
    if text == "Low Risk":
        return "background-color: rgba(16, 185, 129, 0.22); color: #A7F3D0; font-weight: 600;"
    return ""


def highlight_suspicious_text(
    raw_text: str,
    suspicious_terms: list[tuple[str, float]],
) -> str:
    """Return HTML-escaped text with suspicious words and scam phrases highlighted."""
    if not raw_text.strip():
        return ""

    candidates: set[str] = set(_HIGHLIGHT_PHRASES)
    for term, _ in suspicious_terms:
        cleaned = term.strip()
        if len(cleaned) >= 3:
            candidates.add(cleaned)

    ordered = sorted(candidates, key=len, reverse=True)
    pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(item) for item in ordered) + r")\b",
        re.IGNORECASE,
    )

    chunks: list[str] = []
    last_end = 0
    for match in pattern.finditer(raw_text):
        chunks.append(html.escape(raw_text[last_end : match.start()]))
        chunks.append(f'<mark class="js-mark">{html.escape(match.group(0))}</mark>')
        last_end = match.end()
    chunks.append(html.escape(raw_text[last_end:]))
    return "".join(chunks)


def _load_baseline_metrics(path: Path = BASELINE_METRICS_PATH) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return load_metrics(path)


def _render_hero_header() -> None:
    st.markdown(
        """
        <div class="js-hero">
            <div class="js-hero-badge">AI Offer Verification • NLP + Risk Engine</div>
            <h1 class="js-hero-title">🛡️ JobShield — Fake Job &amp; Internship Offer Detector</h1>
            <p class="js-hero-sub">Check any job or internship offer before you trust it</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_risk_meter(result: PredictionResult) -> None:
    score = min(max(int(getattr(result, "risk_score", 0) or 0), 0), 100)
    is_fake = bool(getattr(result, "is_fake", False))
    level = _normalize_level(
        getattr(result, "risk_level", "Low Risk"),
        is_fake=is_fake,
        risk_score=score,
    )
    verdict_label = str(getattr(result, "label", "") or "")
    if level == "Low Risk" and ("fake" in verdict_label.lower() or "suspicious" in verdict_label.lower()):
        level = "Borderline"

    if level == "High Risk":
        color = "#EF4444"
        accent = "#FCA5A5"
        badge = "🚨 High Risk"
        safe_label = verdict_label or "Fake / Suspicious Offer"
    elif level == "Borderline":
        color = "#F59E0B"
        accent = "#FCD34D"
        badge = "⚠️ Borderline"
        safe_label = "Verify before you trust"
    else:
        color = "#10B981"
        accent = "#6EE7B7"
        badge = "✅ Low Risk"
        safe_label = "Likely Genuine Offer"

    st.markdown(
        f"""
        <div class="js-risk-card" style="border-left: 5px solid {color};">
            <div class="js-meter-header">
                <div>
                    <span style="color: {accent}; font-weight: 700; font-size: 1.05rem;">{badge}</span>
                    <span style="color: #CBD5E1; margin-left: 0.6rem;">— {html.escape(safe_label)}</span>
                </div>
                <div class="js-meter-score" style="color: {color};">{score} / 100</div>
            </div>
            <div class="js-meter-track">
                <div class="js-meter-fill" style="width: {score}%; background: linear-gradient(90deg, #14B8A6 0%, {color} 100%);"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_red_flag_chips(result: PredictionResult) -> None:
    st.markdown("#### Detected Red Flags")
    details = getattr(result, "red_flag_details", None) or []
    if not details:
        st.info("No common scam red-flag phrases or metadata warnings were triggered.")
        return

    chips: list[str] = []
    for flag, weight in details:
        if weight >= 25:
            css_class = "js-chip-high"
        elif weight >= 15:
            css_class = "js-chip-med"
        else:
            css_class = "js-chip-low"
        chips.append(
            f'<span class="js-chip {css_class}">'
            f'{html.escape(flag)}'
            f'<span class="js-chip-weight">+{weight}</span>'
            f"</span>"
        )
    st.markdown(f'<div class="js-chip-wrap">{"".join(chips)}</div>', unsafe_allow_html=True)


def _render_action_box(result: PredictionResult) -> None:
    st.markdown("#### What should I do?")
    level = _normalize_level(
        getattr(result, "risk_level", "Low Risk"),
        is_fake=bool(getattr(result, "is_fake", False)),
        risk_score=int(getattr(result, "risk_score", 0) or 0),
    )
    if level == "High Risk":
        st.markdown(
            """
            <div class="js-action-box js-action-high">
                <strong>Do NOT pay any money or share personal documents.</strong>
                <ul style="margin: 0.45rem 0 0 1.2rem;">
                    <li>Never pay registration fees, training kit charges, or "refundable" security deposits via UPI/GPay/PhonePe.</li>
                    <li>Do not send Aadhaar, PAN, bank account numbers, passbook photos, or OTPs.</li>
                    <li>Stop replying on WhatsApp/Telegram and verify the role directly on the company's official careers page.</li>
                    <li>If you already shared money or bank details, report immediately at <strong>cybercrime.gov.in</strong> or call <strong>1930</strong>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif level == "Borderline":
        st.markdown(
            """
            <div class="js-action-box js-action-med">
                <strong>Verify before you trust this offer.</strong>
                <ul style="margin: 0.45rem 0 0 1.2rem;">
                    <li>Check whether the recruiter uses an official company domain email instead of Gmail/Yahoo/Outlook.</li>
                    <li>Verify the company website, LinkedIn profile, and physical address independently.</li>
                    <li>Legitimate employers conduct real interviews and never ask for fees or sensitive IDs before interviewing.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="js-action-box js-action-low">
                <strong>This offer looks consistent with genuine postings.</strong>
                <ul style="margin: 0.45rem 0 0 1.2rem;">
                    <li>Still confirm the sender's official company domain email and interview schedule.</li>
                    <li>Remember: even if an offer looks genuine, never pay an upfront deposit or share OTPs.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _get_git_commit() -> str:
    """Return short git commit hash when running in a git checkout, else 'unavailable'."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        commit = (proc.stdout or "").strip()
        return commit if proc.returncode == 0 and commit else "unavailable"
    except Exception:
        return "unavailable"


def get_runtime_diagnostics() -> dict[str, Any]:
    """Collect environment, model, threshold, and NLTK loader diagnostics."""
    nltk_status = get_nltk_diagnostics()
    model_exists = PIPELINE_PATH.exists()
    model_size_bytes = PIPELINE_PATH.stat().st_size if model_exists else 0
    return {
        "git_commit": _get_git_commit(),
        "cache_version": CACHE_VERSION,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "nltk_version": nltk.__version__,
        "streamlit_version": st.__version__,
        "model_file": PIPELINE_PATH.name,
        "model_size_kb": round(model_size_bytes / 1024.0, 1),
        "decision_threshold": get_decision_threshold(),
        "nltk_stopwords": nltk_status["stopwords"],
        "nltk_wordnet": nltk_status["wordnet"],
        "nltk_punkt": nltk_status["punkt"],
        "nltk_any_fallback": nltk_status["any_fallback"],
    }


def _render_sidebar(metrics: dict[str, Any] | None) -> None:
    with st.sidebar:
        st.header("🛡️ JobShield")
        st.caption("ML + Weighted Risk Engine")

        st.subheader("Model Status")
        if metrics:
            best_name = metrics.get("best_model", "Trained Model")
            best_stats = metrics.get("models", {}).get(best_name, {})
            st.success(f"Active: {best_name}")
            m1, m2 = st.columns(2)
            m1.metric("Fake F1", f"{best_stats.get('f1_fake', 0):.2%}")
            m2.metric("ROC-AUC", f"{best_stats.get('roc_auc', 0):.3f}")
            m3, m4 = st.columns(2)
            m3.metric("Precision", f"{best_stats.get('precision_fake', 0):.2%}")
            m4.metric("Recall", f"{best_stats.get('recall_fake', 0):.2%}")
            if "decision_threshold" in metrics:
                st.caption(f"CV-tuned threshold: `{metrics['decision_threshold']:.2f}`")
        else:
            st.warning("Model not trained yet. Run `python -m src.train`.")

        st.divider()
        st.info(
            "Safety reminder: Legitimate companies never charge UPI registration fees, "
            "training kit deposits, or request OTPs to hire."
        )

        with st.expander("Diagnostics"):
            diag = get_runtime_diagnostics()
            if diag["nltk_any_fallback"]:
                fallback_parts = [
                    name
                    for name in ("stopwords", "wordnet", "punkt")
                    if diag[f"nltk_{name}"] == "fallback"
                ]
                st.warning(
                    f"NLTK fallback active for: {', '.join(fallback_parts)}. "
                    "Predictions may differ slightly from full NLTK resources."
                )
            st.caption(
                f"**Git / Cache:** `{diag['git_commit']}` / `{diag['cache_version']}`\n\n"
                f"**Python:** `{diag['python_version']}`\n\n"
                f"**scikit-learn:** `{diag['sklearn_version']}`\n\n"
                f"**numpy:** `{diag['numpy_version']}`\n\n"
                f"**pandas:** `{diag['pandas_version']}`\n\n"
                f"**nltk:** `{diag['nltk_version']}`\n\n"
                f"**streamlit:** `{diag['streamlit_version']}`\n\n"
                f"**Model:** `{diag['model_file']}` (`{diag['model_size_kb']} KB`)\n\n"
                f"**Threshold:** `{diag['decision_threshold']:.2f}`\n\n"
                f"**NLTK stopwords / wordnet / punkt:** "
                f"`{diag['nltk_stopwords']}` / `{diag['nltk_wordnet']}` / `{diag['nltk_punkt']}`"
            )


def _render_analyzer_tab() -> None:
    st.subheader("Check a Job or Internship Offer")
    st.write(
        "Load a sample, upload an offer letter (`.pdf` or `.txt`), or paste the job description below."
    )

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("Genuine", width="stretch"):
            _apply_sample(SAMPLE_GENUINE)
            st.rerun()
    with b2:
        if st.button("Scam", width="stretch"):
            _apply_sample(SAMPLE_SUSPICIOUS)
            st.rerun()
    with b3:
        if st.button("Tanglish Scam", width="stretch"):
            _apply_sample(SAMPLE_TANGLISH)
            st.rerun()
    with b4:
        if st.button("Clear", width="stretch"):
            _apply_sample(_EMPTY_FORM)
            st.session_state["last_uploaded_key"] = None
            st.rerun()

    uploaded_file = st.file_uploader(
        "Upload Offer Letter or Posting (PDF / TXT)",
        type=["pdf", "txt"],
        help="Text extracted from your PDF or TXT file is placed into the description box below.",
    )
    if uploaded_file is not None:
        upload_key = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.get("last_uploaded_key") != upload_key:
            try:
                extracted = extract_text_from_upload(uploaded_file.name, uploaded_file.getvalue())
                st.session_state["description"] = extracted
                st.session_state["last_uploaded_key"] = upload_key
                st.success(f"Loaded text from `{uploaded_file.name}` into the description box.")
            except ValueError as exc:
                st.error(str(exc))

    with st.form("offer_analysis_form"):
        title = st.text_input(
            "Job / Internship Title",
            key="title",
            placeholder="e.g., Python Developer Intern or Data Entry Specialist",
        )
        description = st.text_area(
            "Job / Internship Description *",
            key="description",
            height=190,
            placeholder="Paste the job/internship offer message, WhatsApp text, or email here...",
        )

        with st.expander("Optional Details (Company Profile, Requirements, Benefits, Metadata)"):
            c1, c2 = st.columns(2)
            with c1:
                location = st.text_input("Location", key="location")
                salary_range = st.text_input("Salary / Stipend", key="salary_range")
                employment_type = st.text_input(
                    "Employment Type",
                    key="employment_type",
                    placeholder="Full-time, Part-time, Internship, Contract",
                )
            with c2:
                industry = st.text_input("Industry", key="industry")
                has_company_logo = st.selectbox(
                    "Company Logo Present?",
                    options=["Not specified", "Yes", "No"],
                    key="has_company_logo",
                )
                has_questions = st.selectbox(
                    "Screening Questions Included?",
                    options=["Not specified", "Yes", "No"],
                    key="has_questions",
                )

            company_profile = st.text_area(
                "Company Profile / About Company", key="company_profile", height=90
            )
            requirements = st.text_area(
                "Requirements / Qualifications", key="requirements", height=90
            )
            benefits = st.text_area("Benefits / Perks", key="benefits", height=75)

        submitted = st.form_submit_button("Analyze Offer", type="primary", width="stretch")

    if not submitted:
        return

    if not description.strip() and not title.strip():
        st.warning("Please enter a job title, paste an offer description, or upload a valid PDF/TXT file.")
        return

    try:
        result = predict_offer(
            title=title,
            description=description,
            company_profile=company_profile,
            requirements=requirements,
            benefits=benefits,
            location=location,
            salary_range=salary_range,
            employment_type=employment_type,
            industry=industry,
            has_company_logo=_TRI_STATE_MAP[has_company_logo],
            has_questions=_TRI_STATE_MAP[has_questions],
        )
    except FileNotFoundError as exc:
        st.error(str(exc))
        return
    except ValueError as exc:
        st.warning(str(exc))
        return

    st.divider()
    st.subheader("Analysis Result")
    _render_risk_meter(result)

    risk_score = int(getattr(result, "risk_score", 0) or 0)
    fake_prob = float(getattr(result, "fake_probability", 0.0) or 0.0)
    real_prob = float(getattr(result, "real_probability", 1.0) or 0.0)
    risk_level = _normalize_level(
        getattr(result, "risk_level", "Low Risk"),
        is_fake=bool(getattr(result, "is_fake", False)),
        risk_score=risk_score,
    )
    trust_signals = getattr(result, "trust_signals", None) or []
    top_suspicious = getattr(result, "top_suspicious_terms", None) or []
    top_genuine = getattr(result, "top_genuine_terms", None) or []
    cleaned_preview = str(getattr(result, "cleaned_preview", "") or "")

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Risk Score", f"{risk_score} / 100")
    col_b.metric("Fake / Scam Probability", f"{fake_prob:.1%}")
    col_c.metric("Genuine Probability", f"{real_prob:.1%}")
    col_d.metric("Risk Level", risk_level)

    _render_red_flag_chips(result)
    if trust_signals:
        st.markdown("#### Trust Signals Detected")
        for sig in trust_signals:
            st.success(f"✓ {sig} *(-5 risk weight)*")
    _render_action_box(result)

    text_for_highlight = "\n".join(part for part in (title.strip(), description.strip()) if part)
    if text_for_highlight:
        st.markdown("#### Highlighted Suspicious Words in Offer Text")
        highlighted_html = highlight_suspicious_text(text_for_highlight, top_suspicious)
        st.markdown(f'<div class="js-highlight-box">{highlighted_html}</div>', unsafe_allow_html=True)

    if top_suspicious or top_genuine:
        st.markdown("#### Top ML Influencing Terms")
        t1, t2 = st.columns(2)
        with t1:
            st.markdown("**Terms pushing toward Fake / Suspicious**")
            if top_suspicious:
                for term, score in top_suspicious:
                    st.write(f"- `{term}` (+{score:.3f})")
            else:
                st.caption("None identified.")
        with t2:
            st.markdown("**Terms pushing toward Genuine**")
            if top_genuine:
                for term, score in top_genuine:
                    st.write(f"- `{term}` (-{score:.3f})")
            else:
                st.caption("None identified.")

    with st.expander("View NLTK Cleaned & Lemmatized Text"):
        st.code(cleaned_preview or "(empty)", language="text")


def _render_model_insights_tab(metrics: dict[str, Any] | None) -> None:
    st.subheader("Model Insights & Evaluation")
    if not metrics:
        st.info("Run `python -m src.train` to generate dataset and model metrics.")
        return

    baseline = _load_baseline_metrics()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Unique Postings", f"{metrics.get('dataset_rows', 0):,}")
    c2.metric("Real Postings (0)", f"{metrics.get('real_count', 0):,}")
    c3.metric("Fake Postings (1)", f"{metrics.get('fake_count', 0):,}")
    c4.metric("Best Model", metrics.get("best_model", "N/A"))

    st.markdown("#### Before vs. After Metrics Comparison")
    comparison_rows: list[dict[str, Any]] = []
    if baseline:
        b_name = baseline.get("best_model", "Baseline")
        b_stats = baseline.get("models", {}).get(b_name, {})
        comparison_rows.append(
            {
                "Stage": f"Before (With {baseline.get('dataset_rows', 17880):,} rows incl. duplicates)",
                "Model": b_name,
                "Threshold": 0.50,
                "Accuracy": b_stats.get("accuracy", 0.0),
                "Fake Precision": b_stats.get("precision_fake", 0.0),
                "Fake Recall": b_stats.get("recall_fake", 0.0),
                "Fake F1": b_stats.get("f1_fake", 0.0),
                "ROC-AUC": b_stats.get("roc_auc", 0.0),
            }
        )

    best_name = metrics.get("best_model", "")
    models = metrics.get("models", {})
    for name, stats in models.items():
        comparison_rows.append(
            {
                "Stage": "After (5-Fold CV Mean)" if name == best_name else "After Candidate (5-Fold CV Mean)",
                "Model": name,
                "Threshold": stats.get("decision_threshold", metrics.get("decision_threshold", 0.5)),
                "Accuracy": stats.get("cv_accuracy_mean", stats.get("accuracy", 0.0)),
                "Fake Precision": stats.get("cv_precision_fake_mean", stats.get("precision_fake", 0.0)),
                "Fake Recall": stats.get("cv_recall_fake_mean", stats.get("recall_fake", 0.0)),
                "Fake F1": stats.get("cv_f1_fake_mean", stats.get("f1_fake", 0.0)),
                "ROC-AUC": stats.get("cv_roc_auc_mean", stats.get("roc_auc", 0.0)),
            }
        )
        comparison_rows.append(
            {
                "Stage": "After (Combined Test Set)" if name == best_name else "After Candidate (Combined Test)",
                "Model": name,
                "Threshold": stats.get("decision_threshold", metrics.get("decision_threshold", 0.5)),
                "Accuracy": stats.get("accuracy", 0.0),
                "Fake Precision": stats.get("precision_fake", 0.0),
                "Fake Recall": stats.get("recall_fake", 0.0),
                "Fake F1": stats.get("f1_fake", 0.0),
                "ROC-AUC": stats.get("roc_auc", 0.0),
            }
        )

    if comparison_rows:
        st.dataframe(pd.DataFrame(comparison_rows), width="stretch", hide_index=True)

    orig_metrics = metrics.get("original_test_metrics")
    indian_metrics = metrics.get("indian_test_metrics")
    if orig_metrics or indian_metrics:
        st.markdown("#### Separate Subset Evaluation (Winning Model)")
        sub_rows = []
        if orig_metrics:
            sub_rows.append(
                {
                    "Dataset Subset": "Original Held-Out Test (3,089 rows)",
                    "Accuracy": orig_metrics.get("accuracy", 0.0),
                    "Fake Precision": orig_metrics.get("precision_fake", 0.0),
                    "Fake Recall": orig_metrics.get("recall_fake", 0.0),
                    "Fake F1": orig_metrics.get("f1_fake", 0.0),
                    "ROC-AUC": orig_metrics.get("roc_auc", 0.0),
                }
            )
        if indian_metrics:
            sub_rows.append(
                {
                    "Dataset Subset": "Indian Self-Created Samples Test (60 rows)",
                    "Accuracy": indian_metrics.get("accuracy", 0.0),
                    "Fake Precision": indian_metrics.get("precision_fake", 0.0),
                    "Fake Recall": indian_metrics.get("recall_fake", 0.0),
                    "Fake F1": indian_metrics.get("f1_fake", 0.0),
                    "ROC-AUC": indian_metrics.get("roc_auc", 0.0),
                }
            )
        st.dataframe(pd.DataFrame(sub_rows), width="stretch", hide_index=True)

    cm = models.get(best_name, {}).get("confusion_matrix")
    if cm:
        st.markdown(f"#### Confusion Matrix — {best_name} (Combined Test Set)")
        cm_df = pd.DataFrame(
            cm,
            index=["Actual Real (0)", "Actual Fake (1)"],
            columns=["Predicted Real (0)", "Predicted Fake (1)"],
        )
        st.dataframe(cm_df, width="stretch")


def _render_safety_guide_tab() -> None:
    st.subheader("Student & Job-Seeker Safety Guide")
    st.write("Learn the most common job and internship scam tactics and how to report fraud immediately.")

    scam_cards = [
        (
            "1. UPI Registration & Training Kit Fees",
            "Scammers ask for a 'refundable' Rs. 299–Rs. 2,500 fee via GPay, PhonePe, or Paytm for ID cards, offer letters, or laptop dispatch.",
        ),
        (
            "2. WhatsApp / Telegram Task Scams",
            "Offers promising Rs. 1,500–Rs. 5,000 daily for liking posts, rating products, or completing Telegram tasks—then trapping victims in prepaid deposits.",
        ),
        (
            "3. Work-From-Home Typing & Captcha Jobs",
            "Promises easy monthly payouts for PDF-to-Word typing or form filling, followed by software login charges or fake legal threats for 'missed targets'.",
        ),
        (
            "4. Fake MNC Offer Letters & OTP Theft",
            "Sends look-alike appointment letters without real interviews and demands Aadhaar, PAN, bank passbook scans, or OTPs.",
        ),
    ]

    col1, col2 = st.columns(2)
    for idx, (heading, body) in enumerate(scam_cards):
        target = col1 if idx % 2 == 0 else col2
        with target:
            st.markdown(
                f"""
                <div class="js-guide-card">
                    <h4 style="color: #5EEAD4; margin-top: 0;">{html.escape(heading)}</h4>
                    <p style="color: #CBD5E1; margin-bottom: 0;">{html.escape(body)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="js-report-box">
            <h3 style="color: #5EEAD4; margin-top: 0;">📢 Report a Scam Immediately</h3>
            <p style="color: #E2E8F0; margin-bottom: 0.5rem;">
                If you encountered a fake job/internship scam or lost money via UPI/bank transfer:
            </p>
            <ul style="color: #E2E8F0; margin: 0 0 0.5rem 1.2rem; line-height: 1.7;">
                <li><strong>National Cyber Crime Reporting Portal:</strong> <a href="https://cybercrime.gov.in" target="_blank" style="color: #5EEAD4;">https://cybercrime.gov.in</a></li>
                <li><strong>National Cyber Crime Helpline (India):</strong> Call <strong>1930</strong> immediately (especially within the first hour for UPI/bank fraud).</li>
                <li><strong>Evidence to save:</strong> Screenshots of WhatsApp/Telegram chats, fake offer letter PDF, UPI transaction ID, phone numbers, and email headers.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_batch_check_tab() -> None:
    st.subheader("Batch Check (CSV Upload)")
    st.write(
        "Upload a CSV file containing a `text` column (and an optional `label` column with `0` for genuine and `1` for scam) "
        "to score multiple job or internship messages at once."
    )
    batch_file = st.file_uploader(
        "Upload CSV for Batch Check",
        type=["csv"],
        key="batch_csv_uploader",
        help="Required column: text. Optional columns: id, label (0 or 1).",
    )
    if batch_file is None:
        return

    try:
        result_df, eval_summary = run_batch_check(batch_file.getvalue())
    except ValueError as exc:
        st.error(str(exc))
        return
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    st.success(f"Analyzed {len(result_df)} rows from `{batch_file.name}`.")
    if eval_summary is not None:
        c1, c2 = st.columns(2)
        c1.metric("Batch Accuracy", f"{eval_summary['accuracy']:.2%}")
        c2.metric("Labeled Rows", f"{eval_summary['count']}")
        cm_df = pd.DataFrame(
            eval_summary["confusion_matrix"],
            index=["Actual Genuine (0)", "Actual Scam (1)"],
            columns=["Predicted Low (0)", "Predicted Flagged (1)"],
        )
        st.markdown("**Batch Confusion Matrix**")
        st.dataframe(cm_df, width="stretch")

    styled = result_df.style.map(_style_batch_risk_level, subset=["risk_level"])
    st.dataframe(styled, width="stretch", hide_index=True)

    csv_bytes = result_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Batch Results (CSV)",
        data=csv_bytes,
        file_name="jobshield_batch_results.csv",
        mime="text/csv",
        width="stretch",
    )


def _render_footer() -> None:
    st.markdown(
        """
        <div class="js-footer">
            🛡️ <strong>JobShield</strong> — Fake Job &amp; Internship Offer Detector •
            BCA Final Year Project, <strong>PSGR Krishnammal College for Women</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def init_nltk(cache_version: str = CACHE_VERSION) -> None:
    """Ensure required NLTK corpora and tokenizers are downloaded once (versioned)."""
    _ = cache_version
    ensure_nltk_resources()


def main() -> None:
    init_nltk(CACHE_VERSION)
    _init_form_state()
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    metrics = load_metrics()
    _render_sidebar(metrics)
    _render_hero_header()

    tab_analyze, tab_batch, tab_insights, tab_safety = st.tabs(
        ["Analyze Offer", "Batch Check", "Model Insights", "Safety Guide"]
    )
    with tab_analyze:
        _render_analyzer_tab()
    with tab_batch:
        _render_batch_check_tab()
    with tab_insights:
        _render_model_insights_tab(metrics)
    with tab_safety:
        _render_safety_guide_tab()

    _render_footer()


if __name__ == "__main__":
    main()
