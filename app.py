"""Streamlit web application for JobShield - Fake Job and Internship Offer Detector."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.predict import load_metrics, predict_offer
from src.preprocess import ensure_nltk_resources

st.set_page_config(
    page_title="JobShield - Fake Job & Internship Offer Detector",
    page_icon="🛡️",
    layout="wide",
)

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

_TRI_STATE_MAP: dict[str, bool | None] = {
    "Not specified": None,
    "Yes": True,
    "No": False,
}


def _init_form_state() -> None:
    defaults = {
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
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _apply_sample(sample: dict[str, str]) -> None:
    for key, value in sample.items():
        st.session_state[key] = value


def _render_sidebar(metrics: dict | None) -> None:
    with st.sidebar:
        st.header("🛡️ JobShield")
        st.caption("Fake Job & Internship Offer Detector")

        st.subheader("Quick Demo Samples")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Genuine Sample", use_container_width=True):
                _apply_sample(SAMPLE_GENUINE)
                st.rerun()
        with col2:
            if st.button("Scam Sample", use_container_width=True):
                _apply_sample(SAMPLE_SUSPICIOUS)
                st.rerun()

        if st.button("Clear Form", use_container_width=True):
            _apply_sample(
                {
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
            )
            st.rerun()

        st.divider()
        st.subheader("Model Status")
        if metrics:
            best_name = metrics.get("best_model", "Trained Model")
            best_stats = metrics.get("models", {}).get(best_name, {})
            st.success(f"Loaded: {best_name}")
            m1, m2 = st.columns(2)
            m1.metric("Fake F1-Score", f"{best_stats.get('f1_fake', 0):.2%}")
            m2.metric("ROC-AUC", f"{best_stats.get('roc_auc', 0):.3f}")
            m3, m4 = st.columns(2)
            m3.metric("Precision (Fake)", f"{best_stats.get('precision_fake', 0):.2%}")
            m4.metric("Recall (Fake)", f"{best_stats.get('recall_fake', 0):.2%}")
        else:
            st.warning("Model not trained yet. Run `python -m src.train`.")

        st.divider()
        st.info(
            "Safety tip: Legitimate employers never ask for registration fees, "
            "training deposits, OTPs, or banking credentials to apply."
        )


def _render_analyzer_tab() -> None:
    st.subheader("Check a Job or Internship Offer")
    st.write(
        "Paste the job or internship details below. JobShield cleans the text with NLTK, "
        "scores it with the trained TF-IDF machine learning model, and highlights common scam signals."
    )

    with st.form("offer_analysis_form"):
        title = st.text_input(
            "Job / Internship Title",
            key="title",
            placeholder="e.g., Python Developer Intern or Data Entry Specialist",
        )
        description = st.text_area(
            "Job / Internship Description *",
            key="description",
            height=180,
            placeholder="Paste the full job or internship offer message here...",
        )

        with st.expander("Optional Details (Company, Requirements, Benefits, Metadata)"):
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

        submitted = st.form_submit_button("Analyze Offer", type="primary", use_container_width=True)

    if not submitted:
        return

    if not description.strip() and not title.strip():
        st.warning("Please enter at least a job title or description to analyze.")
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

    if result.is_fake or result.risk_level == "High Risk":
        st.error(f"**{result.label}** — **{result.risk_level}** (Risk Score: {result.risk_score}/100)")
    elif result.risk_level == "Medium Risk":
        st.warning(f"**{result.label}** — **{result.risk_level}** (Risk Score: {result.risk_score}/100 — Review carefully)")
    else:
        st.success(f"**{result.label}** — **{result.risk_level}** (Risk Score: {result.risk_score}/100)")

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Risk Score", f"{result.risk_score} / 100")
    col_b.metric("Fake / Scam Probability", f"{result.fake_probability:.1%}")
    col_c.metric("Genuine Probability", f"{result.real_probability:.1%}")
    col_d.metric("Risk Tier", result.risk_level)

    st.progress(min(max(result.risk_score / 100.0, 0.0), 1.0))

    st.markdown("#### Rule-Based Warning Signals")
    if result.red_flag_details:
        for flag, weight in result.red_flag_details:
            st.warning(f"• {flag} *(+{weight} risk weight)*")
    elif result.red_flags:
        for flag in result.red_flags:
            st.warning(f"• {flag}")
    else:
        st.info("No common scam red-flag phrases were matched.")

    if result.top_suspicious_terms or result.top_genuine_terms:
        st.markdown("#### Top ML Influencing Terms")
        t1, t2 = st.columns(2)
        with t1:
            st.markdown("**Terms pushing toward Fake / Suspicious**")
            if result.top_suspicious_terms:
                for term, score in result.top_suspicious_terms:
                    st.write(f"- `{term}` (+{score:.3f})")
            else:
                st.caption("None identified.")
        with t2:
            st.markdown("**Terms pushing toward Genuine**")
            if result.top_genuine_terms:
                for term, score in result.top_genuine_terms:
                    st.write(f"- `{term}` (-{score:.3f})")
            else:
                st.caption("None identified.")

    with st.expander("View NLTK Cleaned & Lemmatized Text"):
        st.code(result.cleaned_preview or "(empty)", language="text")


def _render_overview_tab(metrics: dict | None) -> None:
    st.subheader("Dataset & Model Evaluation Overview")
    if not metrics:
        st.info("Run `python -m src.train` to generate dataset and model metrics.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Postings", f"{metrics.get('dataset_rows', 0):,}")
    c2.metric("Real Postings (0)", f"{metrics.get('real_count', 0):,}")
    c3.metric("Fake Postings (1)", f"{metrics.get('fake_count', 0):,}")
    c4.metric("Best Model", metrics.get("best_model", "N/A"))

    models = metrics.get("models", {})
    if models:
        rows = []
        for name, stats in models.items():
            rows.append(
                {
                    "Model": name,
                    "Accuracy": stats.get("accuracy", 0.0),
                    "Precision (Fake)": stats.get("precision_fake", 0.0),
                    "Recall (Fake)": stats.get("recall_fake", 0.0),
                    "F1-Score (Fake)": stats.get("f1_fake", 0.0),
                    "ROC-AUC": stats.get("roc_auc", 0.0),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        best_name = metrics.get("best_model", "")
        cm = models.get(best_name, {}).get("confusion_matrix")
        if cm:
            st.markdown(f"**Confusion Matrix — {best_name}**")
            cm_df = pd.DataFrame(
                cm,
                index=["Actual Real (0)", "Actual Fake (1)"],
                columns=["Predicted Real (0)", "Predicted Fake (1)"],
            )
            st.dataframe(cm_df, use_container_width=True)


@st.cache_resource
def init_nltk() -> None:
    """Ensure required NLTK corpora and tokenizers are downloaded once."""
    ensure_nltk_resources()


def main() -> None:
    init_nltk()
    _init_form_state()
    metrics = load_metrics()
    _render_sidebar(metrics)

    st.title("🛡️ JobShield — Fake Job & Internship Offer Detector")
    st.caption(
        "Detect fake or fraudulent job and internship offers from posting text and red-flag signals."
    )

    tab_analyze, tab_overview = st.tabs(["Analyze Offer", "Dataset & Model Metrics"])
    with tab_analyze:
        _render_analyzer_tab()
    with tab_overview:
        _render_overview_tab(metrics)


if __name__ == "__main__":
    main()
