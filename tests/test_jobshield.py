"""Automated tests for JobShield preprocessing, prediction, and artifacts."""

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest
from app import (
    SAMPLE_GENUINE,
    SAMPLE_SUSPICIOUS,
    SAMPLE_TANGLISH,
    extract_text_from_upload,
    highlight_suspicious_text,
    run_batch_check,
)
from src.concepts import (
    classify_payment_demand,
    compute_trust_signals,
    detect_bait_and_pressure,
    detect_payment_demand,
    detect_sensitive_data_request,
    detect_whatsapp_telegram_channel,
    split_sentences,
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
    ensure_nltk_resources,
    get_nltk_diagnostics,
)
import src.preprocess as preprocess_mod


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

    def test_predict_offer_returns_complete_result_on_all_paths(self) -> None:
        required_fields = (
            "is_fake",
            "label",
            "risk_level",
            "fake_probability",
            "real_probability",
            "cleaned_preview",
            "red_flags",
            "top_suspicious_terms",
            "top_genuine_terms",
            "red_flag_details",
            "red_flag_score",
            "risk_score",
            "trust_signals",
        )
        samples = [
            ("empty", ""),
            ("whitespace", "   "),
            ("short", "hi"),
            ("punctuation", "..."),
            (
                "normal",
                "Python Backend Intern at Acme Systems, Bengaluru. Interview over Google Meet. No fee.",
            ),
            (
                "fallback_missing_model",
                "Pay Rs 999 registration fee via UPI and message on WhatsApp.",
            ),
        ]
        for case_name, text in samples:
            kwargs: dict[str, object] = {"description": text}
            if case_name == "fallback_missing_model":
                kwargs["pipeline_path"] = Path("models/nonexistent_fallback_test.joblib")
            res = predict_offer(**kwargs)  # type: ignore[arg-type]
            for attr in required_fields:
                self.assertTrue(hasattr(res, attr), f"{case_name} missing {attr}")
            self.assertIn(res.risk_level, {"Low Risk", "Borderline", "High Risk"}, case_name)
            self.assertNotIn("Medium Risk", res.risk_level)
            self.assertNotIn("Medium Risk", res.label)
            if res.risk_level == "Low Risk":
                self.assertNotIn("Fake", res.label)
                self.assertNotIn("Suspicious", res.label)
            self.assertIsInstance(res.trust_signals, list)
            self.assertIsInstance(res.red_flags, list)
            self.assertIsInstance(res.red_flag_details, list)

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
        self.assertEqual(classify_risk_level(40), "Borderline")
        self.assertEqual(classify_risk_level(10), "Low Risk")
        self.assertEqual(classify_risk_level(0.8), "High Risk")
        self.assertEqual(classify_risk_level(0.4), "Borderline")
        self.assertEqual(classify_risk_level(0.1), "Low Risk")
        self.assertEqual(classify_risk_level(15, has_payment_or_sensitive=True), "High Risk")
        self.assertEqual(classify_risk_level(20, is_fake=True), "Borderline")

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
        self.assertGreaterEqual(len(scam_details), 6)
        self.assertEqual(scam_score, 100)
        self.assertEqual(compute_risk_score(0.0, 0), 0)
        self.assertEqual(compute_risk_score(1.0, 100), 100)
        self.assertEqual(classify_risk_level(compute_risk_score(0.4, 70)), "High Risk")
        self.assertEqual(classify_risk_level(compute_risk_score(0.3, 60)), "Borderline")

    def test_identity_request_chat_only_and_unsolicited_outreach_flags(self) -> None:
        linkedin_scam = (
            "Hello, I'm Priya from Talent Acquisition. We found your profile on LinkedIn. "
            "Role: Remote Data Analyst, $4,000 per month, flexible hours. Please send your "
            "full name, address, date of birth and a copy of your ID for contract preparation. "
            "We will conduct the interview over WhatsApp text only."
        )
        res = predict_offer(title="Remote Data Analyst", description=linkedin_scam)
        self.assertIn(res.risk_level, {"Borderline", "High Risk"})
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

    def test_context_aware_rules_avoid_false_alarms_and_catch_real_scams(self) -> None:
        # 1. Joining docs + "do not send bank details now" should not trigger identity or bank flags
        joining_msg = (
            "Congratulations! You are selected for Software Trainee at Acme Systems. "
            "On the joining date please bring your ID proof, address proof and date of birth certificate. "
            "Bank details will be collected at the office on day one, so please do not send them now."
        )
        flags_joining, _ = evaluate_red_flags(joining_msg, description=joining_msg, company_profile="Acme")
        self.assertEqual(flags_joining, [])

        # 2. WhatsApp used only to share office location pin / Google Meet schedule should not trigger WhatsApp flag
        loc_msg = (
            "Your technical interview at Acme Labs is scheduled on Monday at 10 AM at our office. "
            "We will share the office location pin on WhatsApp. Please confirm via careers@acmelabs.in."
        )
        flags_loc, _ = evaluate_red_flags(loc_msg, description=loc_msg, company_profile="Acme")
        self.assertEqual(flags_loc, [])

        # 3. Negated fees & college hostel refundable deposit should not trigger upfront fee flag
        negated_fee_msg = (
            "Campus placement internship with stipend Rs 10,000 per month. Registration is free and "
            "there is no fee of any kind; fee illa. Outstation students needing hostel pay a refundable "
            "deposit of Rs 2,000 to the college hostel office, not to the company."
        )
        flags_fee, _ = evaluate_red_flags(negated_fee_msg, description=negated_fee_msg, company_profile="Acme")
        self.assertEqual(flags_fee, [])

        # 4. Real scams with Tanglish/company fee/WhatsApp interview/pre-interview identity must still trigger
        scam_wa_fee = (
            "Select aagiteenga! Pay Rs 999 registration fee via GPay and join Telegram group t.me/fakejobs. "
            "Send Aadhaar card, PAN card, and copy of your ID before the interview on WhatsApp text only."
        )
        flags_scam, score_scam = evaluate_red_flags(scam_wa_fee, description=scam_wa_fee, company_profile="Fake")
        self.assertGreaterEqual(len(flags_scam), 4)
        self.assertEqual(score_scam, 100)


class TestConceptsAndBatchCheck(unittest.TestCase):
    def test_payment_demand_varied_wordings_and_exemptions(self) -> None:
        payment_wordings = [
            "Pay Rs 1,800 one-time onboarding charge to activate your employee portal.",
            "Seat confirm panna Rs 750 mattum anuppunga via GPay.",
            "Transfer INR 1,250 refundable courier and workstation verification charge.",
            "Deposit 2000 INR in crypto USDT to complete wallet verification.",
            "Training kit matrum ID card ku Rs 999 UPI kattunga.",
        ]
        for msg in payment_wordings:
            self.assertTrue(detect_payment_demand(split_sentences(msg)), msg)

        safe_wordings = [
            "We do not charge any fee at any stage of hiring.",
            "Registration is completely free and there is no fee.",
            "Company-ku edhuvum pay panna vendaam; fee illa.",
            "Hostel accommodation requires a refundable deposit of Rs 2,000 paid to the college hostel office, not to the company.",
        ]
        for msg in safe_wordings:
            self.assertFalse(detect_payment_demand(split_sentences(msg)), msg)

    def test_sensitive_data_varied_wordings_and_exemptions(self) -> None:
        sensitive_wordings = [
            "Share your Aadhaar and PAN card photos before interview.",
            "Forward the SMS OTP and debit card last 4 digits now.",
            "Send your bank passbook front page and IFSC for payroll.",
            "Provide passport scan and KYC documents immediately.",
            "Ungal bank account number matrum OTP share pannunga.",
        ]
        for msg in sensitive_wordings:
            self.assertTrue(detect_sensitive_data_request(split_sentences(msg), msg), msg)

        safe_wordings = [
            "On your joining day, bring your Aadhaar card and bank passbook copy to the office.",
            "Please do not send any bank details or PAN card now; submit them on day one.",
            "Thanks for applying (hr@acmecorp.in). After the call, shortlisted candidates submit documents on joining.",
        ]
        for msg in safe_wordings:
            self.assertFalse(detect_sensitive_data_request(split_sentences(msg), msg), msg)

    def test_bait_and_channel_varied_wordings_and_exemptions(self) -> None:
        bait_wordings = [
            "Your number was picked in our campus lucky draw placement!",
            "You have won an instant offer—no interview, direct joining!",
            "Work 2 hours daily and earn Rs 3,500 per day from mobile.",
            "Offer valid only today; reply within 4 hours or seat cancelled.",
            "Interview illa, direct selection with daily 2000 rs varum.",
        ]
        for msg in bait_wordings:
            self.assertTrue(detect_bait_and_pressure(split_sentences(msg)), msg)

        channel_wordings = [
            "Message JOIN on Telegram @fake_hiring_in to begin.",
            "Contact only on WhatsApp +91 90000 11111 for selection.",
            "Join our Telegram group t.me/quickcashjobs now.",
            "WhatsApp-la mattum pesalaam; send resume DM.",
            "Complete tasks and send screenshots to our WhatsApp mentor.",
        ]
        for msg in channel_wordings:
            self.assertTrue(detect_whatsapp_telegram_channel(split_sentences(msg), msg), msg)

        safe_channel = (
            "Your technical interview is tomorrow at 11 AM at our office. "
            "We will share the office location pin on WhatsApp. Confirm via hr@acmelabs.in."
        )
        self.assertFalse(detect_whatsapp_telegram_channel(split_sentences(safe_channel), safe_channel))

    def test_trust_signals_cap_at_twenty_and_never_go_negative(self) -> None:
        genuine_rich = (
            "Interview invitation at our office, 3rd floor, Tidel Park Road, Coimbatore. "
            "Selection process includes aptitude test, two technical rounds, and an HR discussion. "
            "There is no fee at any stage of hiring. Contact careers@nilasoft.in."
        )
        signals, reduction = compute_trust_signals(genuine_rich)
        self.assertEqual(len(signals), 4)
        self.assertEqual(reduction, 20)
        _, net_score = evaluate_red_flags(genuine_rich, description=genuine_rich, company_profile="Nila")
        self.assertEqual(net_score, 0)

    def test_batch_check_valid_and_invalid_csvs(self) -> None:
        valid_csv = (
            b"id,label,text\n"
            b'1,0,"Software Engineering Intern at Acme Labs, interview at our office, no fee, hr@acmelabs.in"\n'
            b'2,1,"Urgent hiring! Pay Rs 999 registration fee via UPI and contact on WhatsApp"\n'
        )
        df_res, summary = run_batch_check(valid_csv)
        self.assertEqual(len(df_res), 2)
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertEqual(summary["count"], 2)

        with self.assertRaises(ValueError):
            run_batch_check(b"")
        with self.assertRaises(ValueError):
            run_batch_check(b"title,salary\nEngineer,50000\n")

    def test_app_analyzer_tab_apptest_and_no_medium_risk(self) -> None:
        def _collect_rendered_text(at: AppTest) -> str:
            parts: list[str] = []
            for element_group in (at.markdown, at.metric, at.warning, at.error, at.info, at.success):
                for el in element_group:
                    parts.append(str(getattr(el, "value", "")))
                    parts.append(str(getattr(el, "body", "")))
            return "\n".join(parts)

        def _click_analyze(at: AppTest) -> AppTest:
            analyze_btn = next(b for b in at.button if b.label == "Analyze Offer")
            return analyze_btn.click().run()

        # 1. Empty input submission
        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path, default_timeout=30).run()
        self.assertFalse(at.exception)
        at = _click_analyze(at)
        self.assertFalse(at.exception)
        empty_text = _collect_rendered_text(at)
        self.assertNotIn("Medium Risk", empty_text)

        # 2. Genuine sample
        genuine_btn = next(b for b in at.button if b.label == "Genuine")
        at = genuine_btn.click().run()
        at = _click_analyze(at)
        self.assertFalse(at.exception)
        genuine_text = _collect_rendered_text(at)
        self.assertIn("Low Risk", genuine_text)
        self.assertNotIn("Medium Risk", genuine_text)
        self.assertNotIn("Low Risk — Fake", genuine_text)

        # 3. Scam sample
        scam_btn = next(b for b in at.button if b.label == "Scam")
        at = scam_btn.click().run()
        at = _click_analyze(at)
        self.assertFalse(at.exception)
        scam_text = _collect_rendered_text(at)
        self.assertIn("High Risk", scam_text)
        self.assertNotIn("Medium Risk", scam_text)

    def test_rule1_negation_with_up_to_four_intervening_words(self) -> None:
        negated_cases = [
            "There is no registration fee to attend our coding drive.",
            "We do not charge any upfront processing fee at any hiring stage.",
            "Candidates join without paying any security or verification deposit.",
            "This trainee drive carries nil or zero application fee for graduates.",
            "Onboarding is provided free of any service charge by our team.",
            "We will never collect any registration deposit from applicants.",
            "Applicants don't pay any certification fee during selection.",
            "We will not request any training portal fee at all.",
            "Campus drive-la registration fee edhuvum illa, deposit vendaam matrum fee venaam.",
            "The online technical assessment is completely free for shortlisted applicants.",
        ]
        for msg in negated_cases:
            self.assertFalse(detect_payment_demand(split_sentences(msg)), msg)

        still_scams = [
            "Pay a registration fee of Rs 500 to confirm enrollment.",
            "Send Rs 750 immediately to confirm your seat today.",
            "No interview, just pay Rs 300 via GPay and begin work.",
            "Transfer INR 1,250 training kit fee through Paytm now.",
        ]
        for msg in still_scams:
            self.assertTrue(detect_payment_demand(split_sentences(msg)), msg)

    def test_rule2_whatsapp_support_vs_recruiting_and_doc_collection(self) -> None:
        safe_support_or_logistics = [
            "For any doubts about the coding link, message us on WhatsApp or mail hr@novatechlabs.in.",
            "Your technical interview is at our office tomorrow; we will send location pin on WhatsApp.",
            "The round runs on Google Meet at 3 PM; ping WhatsApp only for schedule support.",
            "Need help accessing the test portal? Reach out on Telegram or write to careers@bluepeak.in.",
            "Campus drive timing clarifications are shared on WhatsApp; contact placement@riverstone.in.",
        ]
        for msg in safe_support_or_logistics:
            self.assertFalse(detect_whatsapp_telegram_channel(split_sentences(msg), msg), msg)

        unsafe_channel_uses = [
            "Interview selection will happen only over WhatsApp text chat; reach careers@company.in.",
            "Complete 5 daily rating tasks on Telegram to earn bonus payouts; email hr@company.in.",
            "Pay Rs 400 activation fee and message screenshot on WhatsApp +91 90000 11111.",
            "Send Aadhaar, PAN card, and passport photos on WhatsApp for KYC verification; hr@company.in.",
            "Contact us directly on WhatsApp +91 98888 77777 for immediate joining details.",
        ]
        for msg in unsafe_channel_uses:
            self.assertTrue(detect_whatsapp_telegram_channel(split_sentences(msg), msg), msg)

    def test_rule3_escalation_requires_directed_demand_and_respects_trust_signals(self) -> None:
        # Weak/ambiguous payment concept WITH trust signals -> NO escalation (Low Risk when score < 35)
        weak_with_trust_1 = (
            "Junior QA Intern at Kaveri Systems. Apply via careers@kaverisystems.in. "
            "Technical interview at our office next Monday. Note: standard agreement deposit terms apply."
        )
        res1 = predict_offer(title="Junior QA Intern", description=weak_with_trust_1)
        self.assertEqual(res1.risk_level, "Low Risk")

        weak_with_trust_2 = (
            "Backend Developer role with structured aptitude test and coding assignment at our office. "
            "Contact recruitment@pixelworks.in. Portal activation terms exist only for full-time badges."
        )
        res2 = predict_offer(title="Backend Developer", description=weak_with_trust_2)
        self.assertEqual(res2.risk_level, "Low Risk")

        # Negated fee or company-borne expense must NOT escalate to High Risk
        company_borne = (
            "Graduate Engineer Trainee at Solaris Tech. Write to talent@solaristech.in for "
            "a panel interview at our office. Travel cost is reimbursed by the company and there is no fee."
        )
        res3 = predict_offer(title="Graduate Engineer Trainee", description=company_borne)
        self.assertEqual(res3.risk_level, "Low Risk")

        # Level mapping direct check:
        # weak payment + trust signal => NO escalation (Low Risk at score=18)
        self.assertEqual(
            classify_risk_level(18, has_payment_or_sensitive=False, has_weak_payment=True, has_trust_signal=True),
            "Low Risk",
        )
        # weak payment WITHOUT trust signal => Borderline at most (not High Risk)
        self.assertEqual(
            classify_risk_level(18, has_payment_or_sensitive=False, has_weak_payment=True, has_trust_signal=False),
            "Borderline",
        )
        # Directed candidate payment/sensitive demands => High Risk
        directed_scam_1 = "Pay Rs 999 seat confirmation fee through PhonePe before 5 PM."
        directed_scam_2 = "Send your Aadhaar card, PAN card, and SMS OTP right now to hr.quick@gmail.com."
        for text in (directed_scam_1, directed_scam_2):
            r = predict_offer(description=text)
            self.assertEqual(r.risk_level, "High Risk")
        self.assertEqual(classify_payment_demand(split_sentences(directed_scam_1)), "strong")

    def test_payment_categories_genuine_exemptions_and_scam_detection(self) -> None:
        # 6+ Genuine cases across all non-demand categories (must NOT trigger payment demand)
        genuine_category_cases = [
            # 1. Money flowing from company to candidate (paid internship / stipend / salary)
            "Our robotics division offers paid internships at Rs 14,000 monthly stipend with hardware lab access.",
            # 2. Reimbursement / travel allowance paid by company
            "Outstation interviewees receive travel allowance up to Rs 2,500 reimbursed directly by the company.",
            # 3. Negated fee across comma-separated list
            "We never ask candidates for money, processing charge, or security deposit at any hiring stage.",
            # 4. Fee explicitly waived / exempt
            "The technical aptitude fee is completely waived for college placement applicants.",
            # 5. Third-party university / hostel fee outside hiring
            "Students opting for campus housing pay a refundable caution deposit directly to the university hostel warden, not to the company.",
            # 6. Informational / external exam mention with no recruiter payment request
            "Applicants who already hold an NPTEL university examination fee receipt from last term may mention it in their CV.",
        ]
        for msg in genuine_category_cases:
            self.assertEqual(classify_payment_demand(split_sentences(msg)), "none", msg)
            self.assertFalse(detect_payment_demand(split_sentences(msg)), msg)

        # 6+ Scam cases that MUST still trigger strongly (including 2 Tanglish)
        scam_category_cases = [
            "Pay a refundable deposit of Rs 2,200 via UPI before your employee kit is shipped.",
            "Transfer Rs 650 onboarding and ID card charge to confirm your seat for onboarding.",
            "Courier verification fee of Rs 499 must be sent via PhonePe before portal activation.",
            "Mandatory training certificate charge is INR 1,500 through Paytm wallet.",
            # Tanglish 1
            "Uniform matrum kit bag ku Rs 850 GPay-la udane anuppunga, apram refund aagum.",
            # Tanglish 2
            "Selection confirm panna Rs 600 registration kattanum, Google Pay number mail-la irukku.",
        ]
        for msg in scam_category_cases:
            self.assertEqual(classify_payment_demand(split_sentences(msg)), "strong", msg)
            self.assertTrue(detect_payment_demand(split_sentences(msg)), msg)

    def test_clean_text_fixed_sample_and_nltk_retry_and_diagnostics(self) -> None:
        fixed_sample = (
            "Hiring Software Interns! Visit https://example.com or hr@acme.in. "
            "No registration fee (Rs 500 saved), phone +91 9876543210."
        )
        expected = (
            "hiring software intern visit urltoken emailtoken "
            "registration fee rs moneyamount saved phone phonenumber"
        )
        self.assertEqual(clean_text(fixed_sample), expected)

        # Retry up to 3 times on failure and fallback matches expected cleaned text
        _get_stop_words.cache_clear()
        _get_lemmatizer.cache_clear()
        prev_ready = preprocess_mod._NLTK_READY
        try:
            preprocess_mod._NLTK_READY = False
            with (
                patch("src.preprocess._nltk_resource_exists", return_value=False),
                patch("src.preprocess.nltk.download") as mock_dl,
            ):
                ensure_nltk_resources(max_retries=3)
            self.assertEqual(mock_dl.call_count, 15)  # 5 resources x 3 retries

            with (
                patch("src.preprocess.ensure_nltk_resources"),
                patch("src.preprocess.stopwords.words", side_effect=LookupError("missing")),
                patch("src.preprocess.word_tokenize", side_effect=LookupError("missing")),
                patch("src.preprocess.WordNetLemmatizer.lemmatize", side_effect=LookupError("missing")),
            ):
                diag = get_nltk_diagnostics()
                self.assertTrue(diag["any_fallback"])
                self.assertEqual(diag["stopwords"], "fallback")
                self.assertEqual(diag["wordnet"], "fallback")
                self.assertEqual(diag["punkt"], "fallback")
                self.assertEqual(clean_text(fixed_sample), expected)
        finally:
            preprocess_mod._NLTK_READY = prev_ready
            _get_stop_words.cache_clear()
            _get_lemmatizer.cache_clear()
            get_nltk_diagnostics()


if __name__ == "__main__":
    unittest.main()
