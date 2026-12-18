"""Automated tests for JobShield preprocessing, prediction, and artifacts."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd
from app import (
    SAMPLE_GENUINE,
    SAMPLE_SUSPICIOUS,
    SAMPLE_TANGLISH,
    extract_text_from_upload,
    highlight_suspicious_text,
)
from src.predict import (
    METRICS_PATH,
    PIPELINE_PATH,
    classify_risk_level,
    compute_risk_score,
    detect_red_flags,
    evaluate_red_flags,
    get_decision_threshold,
    load_metrics,
    predict_offer,
)
from src.preprocess import (
    NUMERIC_FEATURES,
    _get_lemmatizer,
    _get_stop_words,
    _tokenize_words,
    build_feature_dataframe,
    clean_text,
    combine_job_fields,
)


class TestPreprocessing(unittest.TestCase):
    def test_clean_text_normalizes_html_urls_and_stopwords(self) -> None:
        raw = "Hiring &amp; Mentoring! Visit https://example.com or email hr@example.com #PHONE_abc123#"
        cleaned = clean_text(raw)
        self.assertIn("hiring", cleaned)
        self.assertIn("mentoring", cleaned)
        self.assertIn("urltoken", cleaned)
        self.assertIn("emailtoken", cleaned)
        self.assertIn("phonetoken", cleaned)
        self.assertNotIn("amp", cleaned)

    def test_clean_text_preserves_currency_numbers_and_keywords(self) -> None:
        raw = "Pay Rs. 999 fee via UPI or $50,000 salary, 25000 INR. Call +91 9876543210!"
        cleaned = clean_text(raw)
        self.assertIn("rs", cleaned)
        self.assertIn("fee", cleaned)
        self.assertIn("upi", cleaned)
        self.assertIn("inr", cleaned)
        self.assertIn("moneyamount", cleaned)
        self.assertIn("phonenumber", cleaned)

    def test_combine_job_fields_handles_missing_values(self) -> None:
        combined = combine_job_fields(
            {"title": "Python Intern", "description": None, "location": float("nan")},
            benefits="Mentorship",
        )
        self.assertEqual(combined, "Python Intern Mentorship")

    def test_nltk_fallbacks_prevent_crash_when_corpora_missing(self) -> None:
        _get_stop_words.cache_clear()
        _get_lemmatizer.cache_clear()
        try:
            with (
                patch("src.preprocess.ensure_nltk_resources"),
                patch("src.preprocess.stopwords.words", side_effect=LookupError("missing")),
                patch("src.preprocess.word_tokenize", side_effect=LookupError("missing")),
                patch("src.preprocess.WordNetLemmatizer.lemmatize", side_effect=LookupError("missing")),
            ):
                cleaned = clean_text("This is a test job with Rs. 999 fee and Python")
            self.assertIn("test", cleaned)
            self.assertIn("fee", cleaned)
            self.assertNotIn("this", cleaned)
            self.assertEqual(_tokenize_words("hello world"), ["hello", "world"])
        finally:
            _get_stop_words.cache_clear()
            _get_lemmatizer.cache_clear()


class TestPredictionAndArtifacts(unittest.TestCase):
    def test_relative_model_paths_exist(self) -> None:
        self.assertFalse(PIPELINE_PATH.is_absolute())
        self.assertFalse(METRICS_PATH.is_absolute())
        self.assertTrue(PIPELINE_PATH.exists())
        self.assertTrue(METRICS_PATH.exists())

    def test_metrics_structure(self) -> None:
        metrics = load_metrics()
        self.assertIsNotNone(metrics)
        assert metrics is not None
        self.assertIn("best_model", metrics)
        self.assertIn("models", metrics)
        self.assertEqual(metrics.get("raw_rows"), 18180)
        self.assertEqual(metrics.get("dataset_rows"), 15742)
        self.assertEqual(metrics.get("cv_folds"), 5)
        self.assertIn("original_test_metrics", metrics)
        self.assertIn("indian_test_metrics", metrics)
        best_stats = metrics["models"][metrics["best_model"]]
        self.assertIn("cv_f1_fake_mean", best_stats)
        self.assertIn("decision_threshold", metrics)
        self.assertAlmostEqual(get_decision_threshold(), metrics["decision_threshold"])

    def test_build_feature_dataframe_produces_structured_columns(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "title": "Urgent Data Entry",
                    "description": "Immediate joining! Pay Rs. 999 fee.",
                    "company_profile": "",
                    "salary_range": "",
                    "has_company_logo": 0,
                    "has_questions": 0,
                    "telecommuting": 1,
                }
            ]
        )
        feat_df = build_feature_dataframe(df)
        for col in NUMERIC_FEATURES:
            self.assertIn(col, feat_df.columns)
        self.assertEqual(feat_df["missing_company_profile"].iloc[0], 1.0)
        self.assertEqual(feat_df["missing_salary"].iloc[0], 1.0)
        self.assertEqual(feat_df["moneyamount_count"].iloc[0], 1.0)
        self.assertGreaterEqual(feat_df["urgency_word_count"].iloc[0], 2.0)

    def test_predict_genuine_and_suspicious_samples(self) -> None:
        genuine = predict_offer(
            title=SAMPLE_GENUINE["title"],
            description=SAMPLE_GENUINE["description"],
            company_profile=SAMPLE_GENUINE["company_profile"],
            requirements=SAMPLE_GENUINE["requirements"],
            benefits=SAMPLE_GENUINE["benefits"],
            location=SAMPLE_GENUINE["location"],
            salary_range=SAMPLE_GENUINE["salary_range"],
            employment_type=SAMPLE_GENUINE["employment_type"],
            industry=SAMPLE_GENUINE["industry"],
            has_company_logo=True,
            has_questions=True,
        )
        self.assertFalse(genuine.is_fake)
        self.assertEqual(genuine.risk_level, "Low Risk")
        self.assertLess(genuine.risk_score, 35)

        suspicious = predict_offer(
            title=SAMPLE_SUSPICIOUS["title"],
            description=SAMPLE_SUSPICIOUS["description"],
            company_profile=SAMPLE_SUSPICIOUS["company_profile"],
            requirements=SAMPLE_SUSPICIOUS["requirements"],
            benefits=SAMPLE_SUSPICIOUS["benefits"],
            location=SAMPLE_SUSPICIOUS["location"],
            salary_range=SAMPLE_SUSPICIOUS["salary_range"],
            employment_type=SAMPLE_SUSPICIOUS["employment_type"],
            industry=SAMPLE_SUSPICIOUS["industry"],
            has_company_logo=False,
            has_questions=False,
        )
        self.assertTrue(suspicious.is_fake)
        self.assertEqual(suspicious.risk_level, "High Risk")
        self.assertGreaterEqual(suspicious.risk_score, 65)
        self.assertGreater(len(suspicious.red_flags), 0)
        self.assertGreater(suspicious.red_flag_score, 0)

        indian_scam = predict_offer(
            title="Veetla Irundhu Part Time Job - Daily Earn",
            description=(
                "Urgent velaivaippu! No interview, direct joining. Registration fee Rs. 599 "
                "UPI (hrpay@okaxis) la pay pannunga and screenshot WhatsApp +91 9876543210 ku anupunga."
            ),
            company_profile="",
            has_company_logo=False,
            has_questions=False,
        )
        self.assertTrue(indian_scam.is_fake)

        tanglish_sample = predict_offer(
            title=SAMPLE_TANGLISH["title"],
            description=SAMPLE_TANGLISH["description"],
            company_profile=SAMPLE_TANGLISH["company_profile"],
            requirements=SAMPLE_TANGLISH["requirements"],
            benefits=SAMPLE_TANGLISH["benefits"],
            has_company_logo=False,
            has_questions=False,
        )
        self.assertTrue(tanglish_sample.is_fake)
        self.assertEqual(tanglish_sample.risk_level, "High Risk")

    def test_upload_extraction_and_highlighting(self) -> None:
        txt = extract_text_from_upload("offer.txt", b"Software Intern at Acme Labs")
        self.assertEqual(txt, "Software Intern at Acme Labs")

        with self.assertRaises(ValueError):
            extract_text_from_upload("empty.txt", b"")

        with self.assertRaises(ValueError):
            extract_text_from_upload("bad.pdf", b"%PDF-1.4 corrupted bytes")

        with self.assertRaises(ValueError):
            extract_text_from_upload("image.png", b"pngbytes")

        highlighted = highlight_suspicious_text(
            "Pay <script> registration fee via WhatsApp",
            [("registration", 1.2)],
        )
        self.assertIn("&lt;script&gt;", highlighted)
        self.assertNotIn("<script>", highlighted)
        self.assertIn('<mark class="js-mark">', highlighted)

    def test_predict_offer_rejects_empty_text(self) -> None:
        with self.assertRaises(ValueError):
            predict_offer(description="   ")

    def test_detect_red_flags_and_risk_levels(self) -> None:
        flags = detect_red_flags(
            "Pay a registration fee via WhatsApp for guaranteed job. Apply at bit.ly/scamjob or hr@gmail.com with OTP.",
            description="Short text",
            has_company_logo=False,
            has_questions=False,
            company_profile="",
        )
        self.assertGreaterEqual(len(flags), 6)
        self.assertEqual(classify_risk_level(80), "High Risk")
        self.assertEqual(classify_risk_level(50), "Medium Risk")
        self.assertEqual(classify_risk_level(10), "Low Risk")
        self.assertEqual(classify_risk_level(0.8), "High Risk")
        self.assertEqual(classify_risk_level(0.5), "Medium Risk")
        self.assertEqual(classify_risk_level(0.1), "Low Risk")

    def test_weighted_red_flags_and_conditional_company_profile_warning(self) -> None:
        long_desc = (
            "Join our backend engineering team to build scalable Python services, REST APIs, "
            "automated integration tests, and monitoring dashboards with senior mentors. "
            "Applicants complete a coding assessment and two technical interviews."
        )
        long_flags, long_score = evaluate_red_flags(
            long_desc, description=long_desc, company_profile=""
        )
        self.assertFalse(any("No company profile" in msg for msg, _ in long_flags))
        self.assertEqual(long_score, 0)

        short_desc = "Looking for intern to join immediately."
        short_flags, short_score = evaluate_red_flags(
            short_desc, description=short_desc, company_profile=""
        )
        self.assertTrue(any("No company profile" in msg for msg, _ in short_flags))
        self.assertEqual(short_score, 5)

        scam_text = (
            "Pay registration fee Rs. 999, share OTP and bank account via WhatsApp or "
            "hr@gmail.com, guaranteed job, earn daily, apply at https://bit.ly/fake123"
        )
        scam_details, scam_score = evaluate_red_flags(
            scam_text, description=scam_text, company_profile="Unknown"
        )
        self.assertEqual(len(scam_details), 7)
        self.assertEqual(scam_score, 100)
        self.assertEqual(compute_risk_score(0.0, 0), 0)
        self.assertEqual(compute_risk_score(1.0, 100), 100)
        self.assertEqual(classify_risk_level(compute_risk_score(0.4, 70)), "Medium Risk")

    def test_identity_request_chat_only_and_unsolicited_outreach_flags(self) -> None:
        linkedin_scam = (
            "Hello, I'm Priya from Talent Acquisition. We found your profile on LinkedIn. "
            "Role: Remote Data Analyst, $4,000 per month, flexible hours. Please send your "
            "full name, address, date of birth and a copy of your ID for contract preparation. "
            "We will conduct the interview over WhatsApp text only."
        )
        res = predict_offer(title="Remote Data Analyst", description=linkedin_scam)
        self.assertIn(res.risk_level, {"Medium Risk", "High Risk"})
        self.assertGreaterEqual(res.risk_score, 35)
        self.assertGreaterEqual(res.red_flag_score, 60)
        flag_weights = dict(res.red_flag_details)
        self.assertEqual(
            flag_weights.get(
                "Requests personal identity details (ID copy, DOB, home address, or passport) before any interview"
            ),
            25,
        )
        self.assertEqual(
            flag_weights.get(
                "Conducts interview or hiring only through WhatsApp, Telegram, or text chat"
            ),
            20,
        )
        self.assertEqual(
            flag_weights.get(
                "Unsolicited profile-found outreach with very high USD pay or remote role lacking company name"
            ),
            15,
        )

    def test_genuine_joining_id_and_google_meet_stay_low_risk(self) -> None:
        genuine_res = predict_offer(
            title="Software Engineering Intern",
            company_profile=(
                "Acme Cloud Labs builds developer observability tools in Bengaluru and mentors "
                "university interns each semester."
            ),
            description=(
                "We are looking for a Software Engineering Intern to join our backend platform team. "
                "You will collaborate with senior engineers to build Python APIs and write unit tests. "
                "Shortlisted candidates will attend a technical interview over Google Meet followed by "
                "an engineering manager discussion. Once selected, please bring your ID proof on joining "
                "for HR onboarding."
            ),
            requirements="Pursuing BCA or B.Sc. CS with Python and Git skills.",
            benefits="Monthly stipend and mentorship.",
            has_company_logo=True,
            has_questions=True,
        )
        self.assertEqual(genuine_res.risk_level, "Low Risk")
        self.assertFalse(genuine_res.is_fake)
        self.assertEqual(genuine_res.red_flags, [])


if __name__ == "__main__":
    unittest.main()
