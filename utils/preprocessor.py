"""
utils/preprocessor.py
---------------------
Text cleaning and normalization utilities for resume screening.
Handles URL removal, stopword filtering, and lemmatization.
"""

import re
import nltk
import spacy
from typing import Optional

# Download required NLTK data on first run (only if not already present)
# In Docker, NLTK_DATA env var points to pre-downloaded data at /app/nltk_data
def _ensure_nltk_data():
    """Ensure NLTK data is available, downloading only if necessary."""
    try:
        # Try to load stopwords - if it works, data is present
        from nltk.corpus import stopwords
        stopwords.words("english")
    except LookupError:
        # Data not found, download it
        nltk.download("stopwords", quiet=True)
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)

_ensure_nltk_data()

from nltk.corpus import stopwords

# Load spaCy model once at module level (not per call)
_NLP: Optional[spacy.language.Language] = None
_STOP_WORDS: set = set(stopwords.words("english"))


def _get_nlp() -> spacy.language.Language:
    """Lazily load the spaCy model to avoid startup overhead."""
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    return _NLP


# Tech terms that must survive special-char stripping (order matters: longer first)
_TECH_REPLACEMENTS: list[tuple[str, str]] = [
    (r"asp\.net",    "aspnet"),
    (r"node\.js",    "nodejs"),
    (r"vue\.js",     "vuejs"),
    (r"react\.js",   "reactjs"),
    (r"next\.js",    "nextjs"),
    (r"express\.js", "expressjs"),
    (r"three\.js",   "threejs"),
    (r"angular\.js", "angularjs"),
    (r"c\+\+",       "cplusplus"),
    (r"c#",          "csharp"),
    (r"f#",          "fsharp"),
    (r"\.net",       "dotnet"),
    (r"\br\b",       "rlang"),       # stops standalone "R" being stripped
    (r"power\s*bi",  "powerbi"),
    (r"scikit.learn","scikitlearn"),
    (r"tensorflow",  "tensorflow"),
    (r"pytorch",     "pytorch"),
    (r"openai",      "openai"),
    (r"langchain",   "langchain"),
]


def clean_text(text: str) -> str:
    """
    Clean and normalize raw resume or job description text.

    Steps:
    1. Lowercase all text
    2. Protect tech terms (C++, C#, .NET etc.) with placeholder tokens
    3. Remove URLs and email addresses
    4. Remove special characters but KEEP digits (years of experience matter)
    5. Remove extra whitespace
    6. Lemmatize tokens using spaCy (stopword removal handled here too)

    Args:
        text: Raw input string (resume or job description text).

    Returns:
        Cleaned and lemmatized string, ready for vectorization.
    """
    if not text or not isinstance(text, str):
        return ""

    # Step 1: Lowercase
    text = text.lower()

    # Step 2: Protect tech terms before stripping punctuation
    for pattern, replacement in _TECH_REPLACEMENTS:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    # Step 3: Remove URLs and email addresses
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)

    # Step 4: Remove special characters but KEEP digits
    # Digits carry signal: "5 years", "python3", "gpt4", "top 1%"
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Step 5: Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Step 6: Lemmatize via spaCy — also removes stopwords (single pass)
    nlp = _get_nlp()
    doc = nlp(text)
    lemmatized = [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and len(token.text) >= 2
    ]

    return " ".join(lemmatized)


def extract_keywords(text: str, top_n: int = 20) -> list[str]:
    """
    Extract the most meaningful keywords from a block of text.

    Uses simple frequency analysis after cleaning to identify
    the most relevant terms (useful for keyword gap analysis).

    Args:
        text: Raw input string.
        top_n: Number of top keywords to return.

    Returns:
        List of top keyword strings, sorted by frequency descending.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []

    tokens = cleaned.split()
    freq: dict[str, int] = {}
    for token in tokens:
        freq[token] = freq.get(token, 0) + 1

    sorted_keywords = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return [word for word, _ in sorted_keywords[:top_n]]
