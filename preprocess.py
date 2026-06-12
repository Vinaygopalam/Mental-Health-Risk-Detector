"""Text preprocessing utilities for the mental health risk detector."""
from __future__ import annotations

import re
import string
from functools import lru_cache
from typing import Iterable

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

_REQUIRED_RESOURCES = ["stopwords", "wordnet", "omw-1.4"]


def ensure_nltk_resources() -> None:
    """Download the NLTK corpora required for preprocessing if they are missing."""

    for resource in _REQUIRED_RESOURCES:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


@lru_cache(maxsize=1)
def _stopword_set() -> set[str]:
    ensure_nltk_resources()
    return set(stopwords.words("english"))


@lru_cache(maxsize=1)
def _lemmatizer() -> WordNetLemmatizer:
    ensure_nltk_resources()
    return WordNetLemmatizer()


def preprocess_text(text: object) -> str:
    """Normalize a single text string using the required NLP preprocessing steps."""

    if pd.isna(text):
        return ""

    ensure_nltk_resources()
    normalized = str(text).lower()
    normalized = normalized.translate(str.maketrans("", "", string.punctuation))
    tokens = re.findall(r"[a-z]+", normalized)
    stop_words = _stopword_set()
    lemmatizer = _lemmatizer()
    cleaned_tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in stop_words]
    return " ".join(cleaned_tokens)


def preprocess_series(series: pd.Series) -> pd.Series:
    """Apply preprocessing to an entire pandas Series."""

    return series.fillna("").astype(str).apply(preprocess_text)


def preprocess_texts(texts: Iterable[object]) -> list[str]:
    """Preprocess an iterable of text values."""

    return [preprocess_text(text) for text in texts]
