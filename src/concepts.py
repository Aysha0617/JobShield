"""Concept-based scam and trust signal detectors for JobShield (English, Tamil, Tanglish)."""

from __future__ import annotations

import re

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_FREE_EMAIL_DOMAINS: frozenset[str] = frozenset(
    {
        "gmail.com",
        "yahoo.com",
        "hotmail.com",
        "outlook.com",
        "rediffmail.com",
        "protonmail.com",
        "live.com",
        "ymail.com",
    }
)

# --- 1. Payment Demand (+30) ---
_PAYMENT_RE = re.compile(
    r"(?:"
    r"\b(?:registration|training|kit|uniform|badge|courier|dispatch|verification|"
    r"documentation|portal|activation|onboarding|processing|agreement|starter|"
    r"joining|visa|medical|wallet|stamp)\s+(?:fee|fees|charge|charges|deposit|cost|payment)\b"
    r"|\b(?:pay\s+to\s+apply|security\s+deposit|caution\s+deposit|refundable\s+deposit|"
    r"refundable\s+(?:kit|caution|security|agreement|courier)\s+(?:fee|charge|deposit)|"
    r"seat\s+confirm(?:ation)?\s+(?:fee|charge|payment|panna)|"
    r"activate\s+(?:your\s+)?(?:employee\s+)?(?:account|portal|id)|"
    r"account\s+activation|portal\s+activate|munpanam|starter\s+slab)\b"
    r"|\b(?:upi|gpay|google\s*pay|phonepe|paytm|crypto|usdt|wallet\s+verification)\b"
    r"|\b(?:pay|paid|paying|send|transfer|transferring|deposit|remit|buy)\b[^.\n]{0,45}"
    r"(?:\b(?:rs\.?|inr|usd)\s*\d[\d,]*|\$\s*\d[\d,]*|₹\s*\d[\d,]*|\d[\d,]*\s*(?:rs|inr)\b)"
    r"|(?:\b(?:rs\.?|inr)\s*\d[\d,]*|₹\s*\d[\d,]*|\d[\d,]*\s*(?:rs|inr)\b)[^.\n]{0,45}"
    r"\b(?:fee|fees|charge|charges|deposit|mattum|kattunga|kattanum|anuppunga|anupunga|"
    r"pay\s+pannunga|pay\s+panna|send\s+pannunga|deposit\s+panna|deposit\s+pannunga|"
    r"transfer|confirm|activate|unlock|kit|uniform|courier|badge|certificate)\b"
    r"|ரூ\.?\s*\d[\d,]*[^.\n]{0,35}(?:செலுத்தவும்|அனுப்பவும்|deposit|charge|fee)"
    r")",
    re.IGNORECASE,
)

_FEE_NEGATION_RE = re.compile(
    r"(?:"
    r"\b(?:no\s+fee|no\s+fees|zero\s+fee|zero\s+fees|zero\s+cost|without\s+any\s+fee|"
    r"there\s+is\s+no\s+fee|no\s+fee\s+(?:is\s+)?charged|never\s+(?:ask\s+for|charge)\s+(?:any\s+)?(?:otp|deposit|fee)|"
    r"do\s+not\s+charge|don't\s+charge|not\s+charge\s+(?:any\s+)?fee|"
    r"do\s+not\s+pay|don't\s+pay|do\s+not\s+need\s+to\s+pay|"
    r"registration\s+(?:is\s+)?(?:completely\s+)?free|free\s+of\s+(?:cost|charge)|"
    r"free\s+(?:a|to)\s+(?:apply|register)|provided\s+(?:by\s+the\s+company\s+)?free|"
    r"fee\s+edhuvum\s+illa|edhuvum\s+fee\s+illa|fee\s+illa|fee\s+kedaiyadhu|"
    r"kattanam\s+(?:edhuvum\s+)?illa|edhuvum\s+kattanam\s+illa|"
    r"pay\s+panna\s+vendaam|edhuvum\s+pay\s+panna\s+vendaam)\b"
    r"|கட்டணம்\s+எதுவும்\s+இல்லை|முற்றிலும்\s+இலவசம்"
    r")",
    re.IGNORECASE,
)

_COLLEGE_HOSTEL_EXEMPT_RE = re.compile(
    r"\bhostel\b[^.\n]{0,80}\b(?:college|warden|not\s+to\s+the\s+company|company-ku\s+illa)\b"
    r"|\b(?:college\s+hostel|hostel\s+(?:office|warden))\b",
    re.IGNORECASE,
)

# --- 2. Sensitive Data Request (+30) ---
_SENSITIVE_DATA_RE = re.compile(
    r"(?:"
    r"\b(?:aadhaar|aadhar|pan\s+card|bank\s+account|bank\s+details|bank\s+passbook|"
    r"ifsc|credit\s+card|debit\s+card|ssn|social\s+security|otp|pin\s+number|password|"
    r"passport(?:\s+scan|\s+copy)?|passbook\s+(?:photo|copy|front\s+page)|kyc\s+documents)\b"
    r"|ஆதார்|பான்\s+கார்டு|வங்கி\s+கணக்கு"
    r")",
    re.IGNORECASE,
)

_SENSITIVE_EXEMPT_RE = re.compile(
    r"(?:"
    r"\b(?:do\s+not\s+send|don't\s+send|not\s+send|never\s+ask\s+for|"
    r"on\s+(?:your\s+)?joining|joining\s+(?:day|date|appo)|joining-appo|"
    r"first\s+day|after\s+joining|at\s+the\s+office\s+on\s+day\s+one|"
    r"bring\s+(?:your\s+)?|carry\s+(?:your\s+)?|kondu\s+vaanga|"
    r"ippo\s+anuppa\s+vendaam|anuppa\s+vendaam)\b"
    r"|இப்போது\s+எதுவும்\s+அனுப்ப\s+வேண்டாம்"
    r")",
    re.IGNORECASE,
)

# --- 3. Identity Request Before Interview (+25) & Chat-Only Interview (+20) ---
_IDENTITY_REQUEST_RE = re.compile(
    r"\b(?:"
    r"copy\s+of\s+(?:your\s+)?(?:id|identity|passport|license|national\s+id|government\s+id)"
    r"|id\s+copy|id\s+photograph|government\s+id|national\s+id|passport(?:\s+copy|\s+scan)?"
    r"|date\s+of\s+birth|birth\s+date|\bdob\b|home\s+address|residential\s+address"
    r"|veetu\s+address|full\s+(?:legal\s+)?name(?:,| and)\s+(?:residential\s+|home\s+)?address"
    r"|address\s+proof|id\s+proof"
    r"|(?:send|share|submit|provide|reply\s+with|email)\b[^.\n]{0,65}\b"
    r"(?:date\s+of\s+birth|birth\s+date|home\s+address|residential\s+address|passport|id\s+copy|copy\s+of\s+(?:your\s+)?id)\b"
    r")\b",
    re.IGNORECASE,
)

_IDENTITY_JOINING_SAFE_RE = re.compile(
    r"\b(?:bring|carry|kondu\s+vaanga|on\s+(?:the\s+|your\s+)?joining|joining\s+(?:day|date|appo)|"
    r"joining-appo|first\s+day|after\s+selection|at\s+our\s+office|report\s+(?:at|by|with)|"
    r"documents\s+required\s+on\s+joining|do\s+not\s+send|don't\s+send|not\s+send|"
    r"ippo\s+anuppa\s+vendaam|anuppa\s+vendaam)\b",
    re.IGNORECASE,
)

_IDENTITY_BEFORE_INTERVIEW_RE = re.compile(
    r"\b(?:before\s+(?:any\s+|the\s+|scheduling\s+)?(?:interview|orientation|formal\s+call)|"
    r"prior\s+to\s+(?:screening|interview|our\s+formal\s+call)|"
    r"for\s+(?:contract\s+preparation|contract\s+drafting|compliance\s+drafting)|"
    r"prepare\s+your\s+(?:employment\s+)?agreement|interview-ku\s+munadi|munadi)\b",
    re.IGNORECASE,
)

_CHAT_ONLY_INTERVIEW_RE = re.compile(
    r"(?:"
    r"\b(?:interview|hiring|screening|selection)\b[^.\n]{0,55}\b"
    r"(?:whatsapp|telegram|text(?:\s+chat)?\s+only|chat\s+only)\b"
    r"|\b(?:whatsapp|telegram)\s+(?:text|chat)?\s*only\b"
    r"|\b(?:whatsapp|telegram)-la\s+mattum\b"
    r"|\b(?:text|chat)[- ]only\s+(?:interview|hiring|screening)\b"
    r"|(?:whatsapp|telegram)\s+text\s+chat-[\w]+"
    r")",
    re.IGNORECASE,
)

# --- 4. Bait & Pressure (+20) ---
_BAIT_PRESSURE_RE = re.compile(
    r"(?:"
    r"\b(?:lucky\s+draw|lottery|you\s+(?:have\s+)?won|you\s+won|"
    r"guaranteed\s+job|no\s+interview|zero\s+interview|zero\s+exam|no\s+coding\s+test|"
    r"interview\s+(?:illa|ellam\s+illa|venam)|direct\s+joining|direct\s+selection|"
    r"instant\s+(?:selection|offer)|offer\s+letter\s+(?:today|within)|immediate\s+joining|"
    r"earn\s+daily|daily\s+(?:payout|payment|income|profit|earning)|weekly\s+payout|"
    r"easy\s+money|make\s+money\s+fast|unlimited\s+income|zero\s+(?:prior\s+)?experience|"
    r"limited\s+(?:slots|seats)|offer\s+valid\s+(?:only\s+)?today|valid\s+for\s+\d+\s+hours|"
    r"innaiku\s+mattum\s+valid|within\s+\d+\s+hours\s+or|reply\s+within\s+\d+\s+hours)\b"
    r"|\b(?:\d+\s*(?:hours?|hrs?|mins?|minutes?|maniner\w*)\s+(?:daily|a\s+day|work)|"
    r"daily\s+\d+\s*(?:hours?|hrs?|maniner\w*))\b"
    r"|(?:earn|daily|dinamum)\b[^.\n]{0,35}\b(?:rs\.?|inr)\s*[1-9]\d{2,}\b"
    r"|\b(?:rs\.?|inr)\s*[1-9]\d{2,}\s*(?:per\s+day|daily|/day|per\s+task|varum)\b"
    r"|நேர்முகத்\s+தேர்வு\s+இல்லை"
    r")",
    re.IGNORECASE,
)

# --- 5. Channel & Contact (+15 to +20) ---
_WHATSAPP_TELEGRAM_RE = re.compile(
    r"(?:\b(whatsapp|telegram)\b|\bt\.me/\S+)",
    re.IGNORECASE,
)
_OFFICIAL_INTERVIEW_RE = re.compile(
    r"\b(?:office|office-la|office-ku|in-person|google\s+meet|zoom|video\s+interview|technical\s+interview|at\s+our\s+office)\b",
    re.IGNORECASE,
)
_LOGISTICS_ONLY_RE = re.compile(
    r"\b(?:location|pin|directions|address|schedule|reminder|details)\b",
    re.IGNORECASE,
)
_CHAT_SCAM_ACTION_RE = re.compile(
    r"\b(?:only\s+on\s+whatsapp|whatsapp\s+only|whatsapp\s+text\s+only|whatsapp-la\s+mattum|"
    r"telegram\s+chat|telegram\s+group|join\s+group|join\s+our|channel|task|tasks|"
    r"pay|fee|charge|deposit|upi|gpay|phonepe|paytm|kattunga|kattanum|anuppunga|"
    r"dm|direct\s+selection|no\s+interview|text\s+only)\b",
    re.IGNORECASE,
)

_EMAIL_RE = re.compile(r"\b[\w.+-]+@([a-z0-9-]+(?:\.[a-z0-9-]+)+)\b", re.IGNORECASE)
_SHORT_LINK_RE = re.compile(
    r"\b(?:https?://)?(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|"
    r"rb\.gy|cutt\.ly|shorturl\.at|is\.gd|ow\.ly)/\S+",
    re.IGNORECASE,
)

# --- Unsolicited high-USD / nameless-remote outreach (+15) ---
_UNSOLICITED_PROFILE_RE = re.compile(
    r"\b(?:found|saw|came\s+across|shortlisted|reviewed)\s+your\s+(?:profile|resume|cv)\b",
    re.IGNORECASE,
)
_HIGH_USD_SALARY_RE = re.compile(
    r"(?:\$\s*(?:[2-9],?\d{3}|\d{2,},?\d{3})\b|\b(?:[2-9],?\d{3}|\d{2,},?\d{3})\s*(?:usd|dollars)\b)",
    re.IGNORECASE,
)
_REMOTE_ROLE_RE = re.compile(r"\b(remote|work\s+from\s+home|wfh)\b", re.IGNORECASE)
_NAMED_COMPANY_RE = re.compile(
    r"\b(?:at|with|for|join)\s+[A-Z][A-Za-z0-9&.\- ]+(?:Inc\.?|Ltd\.?|Pvt\.?|LLC|Labs|Systems|Technologies|Solutions|Corp\.?)\b"
)

# --- 6. Trust Signals (reduce red flag score by up to 20) ---
_OFFICE_INTERVIEW_RE = re.compile(
    r"(?:"
    r"\b(?:at\s+our\s+office|in-person\s+(?:technical\s+)?interview|walk-in\s+interview|"
    r"office-ku\s+vandhu|office-la\s+dhaan|office\s+interview|floor|road|park|nagar)\b"
    r"|office-ல்"
    r")",
    re.IGNORECASE,
)
_INTERVIEW_MENTION_RE = re.compile(r"\b(?:interview|round|walk-in)\b|நேர்முகத்\s+தேர்வு", re.IGNORECASE)
_MULTI_STAGE_PROCESS_RE = re.compile(
    r"\b(?:"
    r"aptitude\s+test|coding\s+(?:assignment|test|round)|two\s+technical|"
    r"three\s+interview\s+rounds|rendu\s+(?:technical\s+)?round|panel\s+interview|"
    r"technical\s+(?:and\s+)?hr\s+(?:round|interview|discussion)|"
    r"portfolio\s+review|written\s+test|google\s+meet|zoom"
    r")\b",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    """Split input text into non-empty sentences."""
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text) if part.strip()]


def extract_emails(text: str) -> list[str]:
    """Return all domain parts found in email addresses in `text`."""
    return [m.group(1).lower() for m in _EMAIL_RE.finditer(text)]


def has_official_domain_email(text: str) -> bool:
    """Return True if text includes a corporate/educational non-webmail email address."""
    domains = extract_emails(text)
    return any(domain not in _FREE_EMAIL_DOMAINS for domain in domains)


def has_free_personal_email(text: str) -> bool:
    """Return True if text includes a free personal webmail address."""
    domains = extract_emails(text)
    return any(domain in _FREE_EMAIL_DOMAINS for domain in domains)


def detect_payment_demand(sentences: list[str]) -> bool:
    """Concept (a): upfront payment, fee, deposit, UPI, or Tanglish payment request."""
    for sent in sentences:
        if not _PAYMENT_RE.search(sent):
            continue
        if _FEE_NEGATION_RE.search(sent) or _COLLEGE_HOSTEL_EXEMPT_RE.search(sent):
            continue
        return True
    return False


def detect_sensitive_data_request(sentences: list[str], full_text: str) -> bool:
    """Concept (b): OTP, password, card, bank, Aadhaar, PAN, passport, passbook."""
    official_email = has_official_domain_email(full_text)
    for sent in sentences:
        if not _SENSITIVE_DATA_RE.search(sent):
            continue
        if _SENSITIVE_EXEMPT_RE.search(sent):
            continue
        # Exempt non-financial/non-OTP verification after offer/interview via official email
        if official_email and re.search(r"\b(after\s+the\s+call|shortlisted|offer)\b", sent, re.IGNORECASE):
            if not re.search(r"\b(otp|password|pin\s+number|credit\s+card|debit\s+card)\b", sent, re.IGNORECASE):
                continue
        return True
    return False


def detect_identity_before_interview(sentences: list[str]) -> bool:
    """Concept (c1): ID copy, DOB, home address, or passport requested before interview."""
    for sent in sentences:
        if not _IDENTITY_REQUEST_RE.search(sent):
            continue
        if _IDENTITY_JOINING_SAFE_RE.search(sent) and not _IDENTITY_BEFORE_INTERVIEW_RE.search(sent):
            continue
        return True
    return False


def detect_chat_only_interview(text: str) -> bool:
    """Concept (c2): interview or hiring conducted only over WhatsApp/Telegram/text chat."""
    return bool(_CHAT_ONLY_INTERVIEW_RE.search(text))


def detect_bait_and_pressure(sentences: list[str]) -> bool:
    """Concept (d): lucky draw, unrealistic daily pay, urgency, or no-interview direct joining."""
    for sent in sentences:
        if not _BAIT_PRESSURE_RE.search(sent):
            continue
        if _FEE_NEGATION_RE.search(sent) and "no interview" not in sent.lower():
            continue
        return True
    return False


def detect_whatsapp_telegram_channel(sentences: list[str], full_text: str) -> bool:
    """Concept (e1): WhatsApp/Telegram recruiting (exempt location/schedule sharing for office/Meet/Zoom)."""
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


def detect_shortened_link(text: str) -> bool:
    """Concept (e3): shortened or obfuscated tracking URLs."""
    return bool(_SHORT_LINK_RE.search(text))


def detect_unsolicited_outreach(text: str, company_profile: str = "") -> bool:
    """Unsolicited profile-found outreach with high USD pay or remote role lacking company."""
    return bool(
        _UNSOLICITED_PROFILE_RE.search(text)
        and (
            _HIGH_USD_SALARY_RE.search(text)
            or (
                _REMOTE_ROLE_RE.search(text)
                and not company_profile.strip()
                and not _NAMED_COMPANY_RE.search(text)
            )
        )
    )


def compute_trust_signals(text: str) -> tuple[list[str], int]:
    """Concept (f): trust signals reducing red-flag score by up to 20 total."""
    signals: list[str] = []
    if has_official_domain_email(text):
        signals.append("Uses an official company domain email")
    if _OFFICE_INTERVIEW_RE.search(text) and _INTERVIEW_MENTION_RE.search(text):
        signals.append("Specifies an office location with an in-person interview")
    if _FEE_NEGATION_RE.search(text):
        signals.append("Explicitly states no fee is charged")
    if _MULTI_STAGE_PROCESS_RE.search(text):
        signals.append("Describes a structured multi-stage interview process")

    reduction = min(20, len(signals) * 5)
    return signals, reduction


def extract_concept_features(raw_text: str, company_profile: str = "") -> dict[str, float]:
    """Return numeric concept features (used by both ML pipeline and rule engine)."""
    sentences = split_sentences(raw_text)
    payment = float(detect_payment_demand(sentences))
    sensitive = float(detect_sensitive_data_request(sentences, raw_text))
    bait = float(detect_bait_and_pressure(sentences))
    channel = float(
        detect_whatsapp_telegram_channel(sentences, raw_text)
        or has_free_personal_email(raw_text)
        or detect_shortened_link(raw_text)
    )
    _, trust_reduction = compute_trust_signals(raw_text)
    return {
        "payment_demand": payment,
        "sensitive_data": sensitive,
        "bait": bait,
        "channel": channel,
        "trust_signal": float(trust_reduction) / 20.0,
    }
