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
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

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

_NLTK_RESOURCES: tuple[tuple[str, str], ...] = (
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("tokenizers/punkt", "punkt"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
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


def _get_writable_nltk_dir() -> str:
    """Return a writable directory for downloading NLTK resources."""
    candidates = [
        os.environ.get("NLTK_DATA"),
        str(Path.home() / "nltk_data"),
        str(Path(tempfile.gettempdir()) / "nltk_data"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            path = Path(candidate)
            path.mkdir(parents=True, exist_ok=True)
            if str(path) not in nltk.data.path:
                nltk.data.path.insert(0, str(path))
            return str(path)
        except OSError:
            continue
    return str(Path(tempfile.gettempdir()) / "nltk_data")


@lru_cache(maxsize=1)
def ensure_nltk_resources() -> None:
    """Download required NLTK corpora and tokenizers if not already present."""
    download_dir: str | None = None
    for resource_path, package_name in _NLTK_RESOURCES:
        found = False
        for candidate in (resource_path, f"{resource_path}.zip"):
            try:
                nltk.data.find(candidate)
                found = True
                break
            except LookupError:
                continue
        if not found:
            if download_dir is None:
                download_dir = _get_writable_nltk_dir()
            nltk.download(package_name, download_dir=download_dir, quiet=True)


@lru_cache(maxsize=1)
def _get_stop_words() -> frozenset[str]:
    ensure_nltk_resources()
    return frozenset(stopwords.words("english")) - _PRESERVED_TOKENS


@lru_cache(maxsize=1)
def _get_lemmatizer() -> WordNetLemmatizer:
    ensure_nltk_resources()
    return WordNetLemmatizer()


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

    tokens = word_tokenize(normalized)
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
