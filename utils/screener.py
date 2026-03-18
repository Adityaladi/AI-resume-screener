"""
utils/screener.py
-----------------
Core resume screening logic:
  - predict_role(): classifies a resume into a job category
  - match_score():  computes cosine similarity between resume and job description
                    and identifies missing keywords
"""

import os
import joblib
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

from utils.preprocessor import clean_text, extract_keywords

# ─── Model paths ──────────────────────────────────────────────────────────────
_BASE_DIR = Path(__file__).resolve().parent.parent
_MODELS_DIR = _BASE_DIR / "models"

_CLASSIFIER_PATH = _MODELS_DIR / "classifier.pkl"
_VECTORIZER_PATH = _MODELS_DIR / "vectorizer.pkl"
_ENCODER_PATH    = _MODELS_DIR / "label_encoder.pkl"

# ─── Module-level model cache (loaded once at startup) ────────────────────────
_classifier = None
_vectorizer = None
_label_encoder = None


def _load_models() -> None:
    """
    Load classifier, TF-IDF vectorizer, and label encoder from disk.
    Called once at module load time. Raises RuntimeError if files are missing.
    """
    global _classifier, _vectorizer, _label_encoder

    missing = [
        str(p) for p in [_CLASSIFIER_PATH, _VECTORIZER_PATH, _ENCODER_PATH]
        if not p.exists()
    ]
    if missing:
        raise RuntimeError(
            f"Model files not found: {missing}. "
            "Please run notebooks/model_training.py first to generate them."
        )

    _classifier    = joblib.load(_CLASSIFIER_PATH)
    _vectorizer    = joblib.load(_VECTORIZER_PATH)
    _label_encoder = joblib.load(_ENCODER_PATH)


def models_loaded() -> bool:
    """Return True if all models are loaded and ready."""
    return all(m is not None for m in [_classifier, _vectorizer, _label_encoder])


def predict_role(resume_text: str) -> dict:
    """
    Predict the most likely job category for a given resume.

    Args:
        resume_text: Raw (uncleaned) resume text.

    Returns:
        dict with keys:
            - "predicted_role" (str): Human-readable category name.
            - "confidence" (str): Confidence percentage string (e.g., "87.3%").
    """
    if not models_loaded():
        _load_models()

    if not resume_text or not isinstance(resume_text, str):
        raise ValueError("resume_text must be a non-empty string.")

    cleaned = clean_text(resume_text)
    vectorized = _vectorizer.transform([cleaned])

    # Get class probabilities when available (SVC uses decision_function if no proba)
    if hasattr(_classifier, "predict_proba"):
        probabilities = _classifier.predict_proba(vectorized)[0]
        predicted_index = np.argmax(probabilities)
        confidence = round(float(probabilities[predicted_index]) * 100, 1)
    else:
        # Fall back to decision function for linear SVMs
        decision = _classifier.decision_function(vectorized)[0]
        predicted_index = np.argmax(decision)
        # Normalize to a 0-100 confidence estimate
        confidence = round(min(abs(float(decision[predicted_index])) * 10, 100.0), 1)

    predicted_label = _classifier.predict(vectorized)[0]
    predicted_role = _label_encoder.inverse_transform([predicted_label])[0]

    return {
        "predicted_role": predicted_role,
        "confidence": f"{confidence}%",
    }


def match_score(resume_text: str, job_description: str) -> dict:
    """
    Compute how well a resume matches a given job description.

    Uses TF-IDF cosine similarity for the overall match score,
    and keyword overlap analysis for gap identification.

    Args:
        resume_text:     Raw (uncleaned) resume text.
        job_description: Raw (uncleaned) job description text.

    Returns:
        dict with keys:
            - "score" (str): Match percentage (e.g., "78.5%").
            - "matching_keywords" (list[str]): Keywords present in both.
            - "missing_keywords"  (list[str]): JD keywords absent from resume.
    """
    if not models_loaded():
        _load_models()

    if not resume_text or not isinstance(resume_text, str):
        raise ValueError("resume_text must be a non-empty string.")
    if not job_description or not isinstance(job_description, str):
        raise ValueError("job_description must be a non-empty string.")

    cleaned_resume = clean_text(resume_text)
    cleaned_jd     = clean_text(job_description)

    # ── Cosine similarity via saved TF-IDF vectorizer ────────────────────────
    resume_vec = _vectorizer.transform([cleaned_resume])
    jd_vec     = _vectorizer.transform([cleaned_jd])

    similarity = cosine_similarity(resume_vec, jd_vec)[0][0]
    score = round(float(similarity) * 100, 1)

    # ── Keyword gap analysis ──────────────────────────────────────────────────
    # Use a fresh local TF-IDF fitted on both docs to extract JD keywords
    local_tfidf = TfidfVectorizer(max_features=50, stop_words="english")
    try:
        local_tfidf.fit([cleaned_resume, cleaned_jd])
        jd_keywords = set(local_tfidf.get_feature_names_out())
    except ValueError:
        jd_keywords = set()

    resume_tokens = set(cleaned_resume.split())

    matching_keywords = sorted(jd_keywords & resume_tokens)
    missing_keywords  = sorted(jd_keywords - resume_tokens)

    return {
        "score":            f"{score}%",
        "matching_keywords": matching_keywords,
        "missing_keywords":  missing_keywords,
    }


# ── Auto-load models when module is imported ──────────────────────────────────
try:
    _load_models()
except RuntimeError as _e:
    # Models not trained yet — will be loaded lazily on first call
    pass
