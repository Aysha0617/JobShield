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

_PLACEHOLDER_RE = re.compile(r"#(URL|EMAIL|PHONE)_[a-fA-F0-9]+#")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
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
    return frozenset(stopwords.words("english"))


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


def clean_text(text: object) -> str:
    """Clean, tokenize, remove stopwords, and lemmatize job posting text."""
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
    normalized = normalized.lower()
    normalized = _NON_ALPHA_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()

    if not normalized:
        return ""

    stop_words = _get_stop_words()
    lemmatizer = _get_lemmatizer()

    tokens = word_tokenize(normalized)
    cleaned_tokens = [
        lemmatizer.lemmatize(token)
        for token in tokens
        if len(token) > 1 and token not in stop_words
    ]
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
