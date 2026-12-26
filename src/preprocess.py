"""Text cleaning and NLTK preprocessing helpers for JobShield."""

from __future__ import annotations

import html
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from src.concepts import extract_concept_features

TEXT_FIELDS: tuple[str, ...] = (
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    "has_company_logo",
    "has_questions",
    "telecommuting",
    "missing_company_profile",
    "missing_salary",
    "text_length",
    "moneyamount_count",
    "urgency_word_count",
    "payment_demand",
    "sensitive_data",
    "bait",
    "channel",
    "trust_signal",
)

MODEL_FEATURE_COLS: tuple[str, ...] = ("cleaned_text",) + NUMERIC_FEATURES

_NLTK_RESOURCES: tuple[tuple[str, str], ...] = (
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
)

_PRESERVED_TOKENS: frozenset[str] = frozenset(
    {
        "fee",
        "rs",
        "inr",
        "upi",
        "moneyamount",
        "phonenumber",
        "numbertoken",
        "urltoken",
        "emailtoken",
        "phonetoken",
    }
)

# Safe fallback English stopword set used if NLTK corpora cannot be downloaded at runtime.
_BUILTIN_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "ain", "all", "am", "an",
        "and", "any", "are", "aren", "as", "at", "be", "because", "been", "before",
        "being", "below", "between", "both", "but", "by", "can", "couldn", "d", "did",
        "didn", "do", "does", "doesn", "doing", "don", "down", "during", "each", "few",
        "for", "from", "further", "had", "hadn", "has", "hasn", "have", "haven",
        "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
        "how", "i", "if", "in", "into", "is", "isn", "it", "its", "itself", "just",
        "ll", "m", "ma", "me", "mightn", "more", "most", "mustn", "my", "myself",
        "needn", "no", "nor", "not", "now", "o", "of", "off", "on", "once", "only",
        "or", "other", "our", "ours", "ourselves", "out", "over", "own", "re", "s",
        "same", "shan", "she", "should", "shouldn", "so", "some", "such", "t", "than",
        "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these",
        "they", "this", "those", "through", "to", "too", "under", "until", "up", "ve",
        "very", "was", "wasn", "we", "were", "weren", "what", "when", "where", "which",
        "while", "who", "whom", "why", "will", "with", "won", "wouldn", "y", "you",
        "your", "yours", "yourself", "yourselves",
        "aren't", "couldn't", "didn't", "doesn't", "don't", "hadn't", "hasn't",
        "haven't", "he'd", "he'll", "he's", "i'd", "i'll", "i'm", "i've", "isn't",
        "it'd", "it'll", "it's", "mightn't", "mustn't", "needn't", "shan't", "she'd",
        "she'll", "she's", "should've", "shouldn't", "that'll", "they'd", "they'll",
        "they're", "they've", "wasn't", "we'd", "we'll", "we're", "we've", "weren't",
        "won't", "wouldn't", "you'd", "you'll", "you're", "you've",
    }
)

_PLACEHOLDER_RE = re.compile(r"#(URL|EMAIL|PHONE)_[a-fA-F0-9]+#")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_HTML_TAG_RE = re.compile(r"<[^>]+>")

# Currency & money patterns (kept distinct from general numbers and preserved keywords)
_SYMBOL_MONEY_RE = re.compile(
    r"[$₹€£]\s*\d[\d,]*(?:\.\d+)?(?:\s*[kKmM])?"
    r"(?:\s*[-–to]+\s*[$₹€£]?\s*\d[\d,]*(?:\.\d+)?(?:\s*[kKmM])?)?",
    re.IGNORECASE,
)
_PREFIX_WORD_MONEY_RE = re.compile(
    r"\b(rs|inr|usd|eur|gbp)\.?\s*\d[\d,]*(?:\.\d+)?(?:\s*[kKmM])?"
    r"(?:\s*[-–to]+\s*(?:rs|inr|usd|eur|gbp)?\.?\s*\d[\d,]*(?:\.\d+)?(?:\s*[kKmM])?)?\b",
    re.IGNORECASE,
)
_SUFFIX_WORD_MONEY_RE = re.compile(
    r"\b\d[\d,]*(?:\.\d+)?(?:\s*[kKmM])?(?:\s*[-–]\s*\d[\d,]*(?:\.\d+)?(?:\s*[kKmM])?)?"
    r"\s*(rs|inr|usd|eur|gbp)\b",
    re.IGNORECASE,
)

# Phone numbers: +country prefixes, parenthesized area codes, 3-group separated numbers, or 10-12 digits
_PHONE_RE = re.compile(
    r"(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,5}\)[\s.-]?\d{3,5}[\s.-]?\d{3,4}"
    r"|\b\d{3,5}[\s.-]\d{3,4}[\s.-]\d{3,4}\b"
    r"|\+\d{8,15}\b"
    r"|\b\d{10,12}\b)"
)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*[kKmM]?\b")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")
_URGENCY_RE = re.compile(
    r"\b(urgent|urgently|immediate|immediately|asap|hurry|"
    r"limited slots?|limited seats?|act now|apply now|no interview|"
    r"direct selection|instant offer|today only|guaranteed job)\b",
    re.IGNORECASE,
)

_NLTK_READY = False
_NLTK_STATUS: dict[str, str] = {
    "stopwords": "unknown",
    "wordnet": "unknown",
    "punkt": "unknown",
}


class _FallbackLemmatizer:
    """Fallback noun lemmatizer approximating WordNet plural stripping if corpora fail."""

    def lemmatize(self, word: str) -> str:
        if len(word) <= 3:
            return word
        if word.endswith("ies") and len(word) > 4:
            return word[:-3] + "y"
        if word.endswith("sses") and len(word) > 5:
            return word[:-2]
        if word.endswith(("xes", "ches", "shes", "zes")) and len(word) > 4:
            return word[:-2]
        if word.endswith("s") and not word.endswith(("ss", "us", "is")):
            return word[:-1]
        return word


_IdentityLemmatizer = _FallbackLemmatizer


def _is_dir_writable(path: Path) -> bool:
    """Verify that a directory exists (or can be created) and is writable."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".nltk_write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def _register_nltk_path(path: Path) -> None:
    """Ensure a directory is on nltk.data.path."""
    path_str = str(path)
    if path_str not in nltk.data.path:
        nltk.data.path.insert(0, path_str)


def _get_writable_nltk_dir() -> Path:
    """Return a writable directory for storing NLTK resources and register it."""
    candidates = [
        os.environ.get("NLTK_DATA"),
        str(Path(tempfile.gettempdir()) / "nltk_data"),
        str(Path.cwd() / "nltk_data"),
        str(Path.home() / "nltk_data"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if _is_dir_writable(path):
            _register_nltk_path(path)
            return path

    fallback = Path(tempfile.gettempdir()) / "nltk_data"
    _register_nltk_path(fallback)
    return fallback


def _nltk_resource_exists(resource_path: str) -> bool:
    """Return True if an NLTK resource is available in nltk.data.path."""
    for candidate in (resource_path, f"{resource_path}.zip"):
        try:
            nltk.data.find(candidate)
            return True
        except LookupError:
            continue
    return False


def ensure_nltk_resources(max_retries: int = 3) -> None:
    """Download required NLTK corpora and tokenizers into a writable directory (with retries)."""
    global _NLTK_READY
    if _NLTK_READY:
        return

    download_dir = _get_writable_nltk_dir()
    all_present = True

    for resource_path, package_name in _NLTK_RESOURCES:
        if _nltk_resource_exists(resource_path):
            continue
        for _ in range(max(1, max_retries)):
            try:
                nltk.download(
                    package_name,
                    download_dir=str(download_dir),
                    quiet=True,
                    raise_on_error=False,
                )
            except Exception:
                pass
            if _nltk_resource_exists(resource_path):
                break
        if not _nltk_resource_exists(resource_path):
            all_present = False

    if all_present:
        _NLTK_READY = True


# Run once at module import so Streamlit Cloud / any entry point has NLTK ready early.
ensure_nltk_resources()


@lru_cache(maxsize=1)
def _get_stop_words() -> frozenset[str]:
    """Load English stopwords, falling back to a built-in list if unavailable."""
    ensure_nltk_resources()
    try:
        words = frozenset(stopwords.words("english")) - _PRESERVED_TOKENS
        _NLTK_STATUS["stopwords"] = "loaded"
        return words
    except (LookupError, OSError):
        _NLTK_STATUS["stopwords"] = "fallback"
        return _BUILTIN_STOPWORDS - _PRESERVED_TOKENS


@lru_cache(maxsize=1)
def _get_lemmatizer() -> WordNetLemmatizer | _FallbackLemmatizer:
    """Load WordNetLemmatizer, falling back safely if WordNet corpus is unavailable."""
    ensure_nltk_resources()
    try:
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("testing")
        _NLTK_STATUS["wordnet"] = "loaded"
        return lemmatizer
    except (LookupError, OSError):
        _NLTK_STATUS["wordnet"] = "fallback"
        return _FallbackLemmatizer()


def _tokenize_words(text: str) -> list[str]:
    """Tokenize normalized text using NLTK punkt, falling back to whitespace split."""
    ensure_nltk_resources()
    try:
        tokens = word_tokenize(text)
        _NLTK_STATUS["punkt"] = "loaded"
        return tokens
    except (LookupError, OSError):
        _NLTK_STATUS["punkt"] = "fallback"
        return text.split()


def get_nltk_diagnostics() -> dict[str, object]:
    """Return status ('loaded' vs 'fallback') for stopwords, wordnet, and punkt."""
    _get_stop_words()
    _get_lemmatizer()
    _tokenize_words("test sample")
    return {
        "stopwords": _NLTK_STATUS["stopwords"],
        "wordnet": _NLTK_STATUS["wordnet"],
        "punkt": _NLTK_STATUS["punkt"],
        "any_fallback": any(val == "fallback" for val in _NLTK_STATUS.values()),
    }


def _safe_str(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null"} else text


def combine_job_fields(
    record: Mapping[str, object] | None = None,
    *,
    fields: Iterable[str] = TEXT_FIELDS,
    **kwargs: object,
) -> str:
    """Combine relevant job posting fields into a single text string."""
    source: dict[str, object] = dict(record) if record is not None else {}
    source.update(kwargs)

    parts = [_safe_str(source.get(field)) for field in fields]
    return " ".join(part for part in parts if part)


def _replace_numbers_and_currency(text: str) -> str:
    """Normalize currency amounts, phone numbers, and standalone numbers into tokens."""
    normalized = _SYMBOL_MONEY_RE.sub(" moneyamount ", text)
    normalized = _PREFIX_WORD_MONEY_RE.sub(
        lambda m: f" {m.group(1).lower()} moneyamount ", normalized
    )
    normalized = _SUFFIX_WORD_MONEY_RE.sub(
        lambda m: f" moneyamount {m.group(1).lower()} ", normalized
    )
    normalized = _PHONE_RE.sub(" phonenumber ", normalized)
    normalized = _NUMBER_RE.sub(" numbertoken ", normalized)
    return normalized


def clean_text(text: object) -> str:
    """Clean, normalize numbers/currency, tokenize, remove stopwords, and lemmatize."""
    raw = _safe_str(text)
    if not raw:
        return ""

    normalized = html.unescape(raw)
    normalized = _PLACEHOLDER_RE.sub(
        lambda m: f" {m.group(1).lower()}token ", normalized
    )
    normalized = _URL_RE.sub(" urltoken ", normalized)
    normalized = _EMAIL_RE.sub(" emailtoken ", normalized)
    normalized = _HTML_TAG_RE.sub(" ", normalized)
    normalized = _replace_numbers_and_currency(normalized)
    normalized = normalized.lower()
    normalized = _NON_ALPHA_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()

    if not normalized:
        return ""

    stop_words = _get_stop_words()
    lemmatizer = _get_lemmatizer()

    tokens = _tokenize_words(normalized)
    cleaned_tokens: list[str] = []
    for token in tokens:
        if token in _PRESERVED_TOKENS:
            cleaned_tokens.append(token)
        elif len(token) > 1 and token not in stop_words:
            cleaned_tokens.append(lemmatizer.lemmatize(token))
    return " ".join(cleaned_tokens)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the dataset with combined raw text and cleaned text."""
    ensure_nltk_resources()
    result = df.copy()
    for col in TEXT_FIELDS:
        if col not in result.columns:
            result[col] = ""
        else:
            result[col] = result[col].fillna("")

    result["combined_text"] = (
        result[list(TEXT_FIELDS)]
        .astype(str)
        .agg(" ".join, axis=1)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    result["cleaned_text"] = result["combined_text"].map(clean_text)
    return result


def _coerce_binary_column(series: pd.Series, default: float) -> pd.Series:
    """Convert boolean/0-1 values to float, filling missing/unknown with `default`."""
    mapped = series.map(
        lambda v: (
            1.0
            if v is True or str(v).strip().lower() in {"1", "1.0", "true", "yes"}
            else (
                0.0
                if v is False or str(v).strip().lower() in {"0", "0.0", "false", "no"}
                else np.nan
            )
        )
    )
    return pd.to_numeric(mapped, errors="coerce").fillna(default).astype(float)


def build_feature_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Build text + engineered numeric features consumed by the ColumnTransformer."""
    working = (
        df.copy()
        if {"combined_text", "cleaned_text"}.issubset(df.columns)
        else preprocess_dataframe(df)
    )

    for col, default in (
        ("has_company_logo", 0.5),
        ("has_questions", 0.5),
        ("telecommuting", 0.0),
    ):
        if col in working.columns:
            working[col] = _coerce_binary_column(working[col], default=default)
        else:
            working[col] = float(default)

    company_series = (
        working["company_profile"].fillna("").astype(str).str.strip()
        if "company_profile" in working.columns
        else pd.Series("", index=working.index)
    )
    salary_series = (
        working["salary_range"].fillna("").astype(str).str.strip()
        if "salary_range" in working.columns
        else pd.Series("", index=working.index)
    )

    working["missing_company_profile"] = (company_series == "").astype(float)
    working["missing_salary"] = (salary_series == "").astype(float)
    working["text_length"] = np.log1p(
        working["combined_text"].fillna("").astype(str).str.len().astype(float)
    )
    working["moneyamount_count"] = (
        working["cleaned_text"]
        .fillna("")
        .astype(str)
        .str.count(r"\bmoneyamount\b")
        .astype(float)
    )
    working["urgency_word_count"] = (
        working["combined_text"]
        .fillna("")
        .astype(str)
        .str.count(_URGENCY_RE)
        .astype(float)
    )

    company_profiles = (
        working["company_profile"].fillna("").astype(str).tolist()
        if "company_profile" in working.columns
        else [""] * len(working)
    )
    concept_rows = [
        extract_concept_features(raw_text, company_profile=cp)
        for raw_text, cp in zip(
            working["combined_text"].fillna("").astype(str).tolist(),
            company_profiles,
        )
    ]
    concept_df = pd.DataFrame(concept_rows, index=working.index)
    for col in ("payment_demand", "sensitive_data", "bait", "channel", "trust_signal"):
        working[col] = concept_df[col].astype(float)
    return working
