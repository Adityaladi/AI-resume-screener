"""
utils/screener.py
-----------------
Core resume screening logic:
  - predict_role(): classifies a resume using sentence-transformer embeddings
  - match_score():  computes semantic similarity between resume and job description

Architecture change (v2):
  - predict_role now uses SentenceTransformer embeddings (not TF-IDF)
  - This matches the new model_training.py pipeline
  - match_score unchanged — already used ST embeddings
"""

import logging
import joblib
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer

from utils.preprocessor import clean_text

log = logging.getLogger(__name__)

# ─── Sentence Transformer (shared for both predict and match) ─────────────────
_st_model = None
_ST_MODEL_NAME = "all-MiniLM-L6-v2"  # default — overridden by classifier metadata


def _get_st_model(model_name: str = None) -> SentenceTransformer:
    """Lazy-load sentence transformer. Reuses instance across calls."""
    global _st_model, _ST_MODEL_NAME
    name = model_name or _ST_MODEL_NAME
    if _st_model is None:
        log.info(f"Loading SentenceTransformer: {name}")
        _st_model = SentenceTransformer(name)
        _ST_MODEL_NAME = name
    return _st_model


# ─── Model paths ──────────────────────────────────────────────────────────────
_BASE_DIR = Path(__file__).resolve().parent.parent
_MODELS_DIR = _BASE_DIR / "models"
_CLASSIFIER_PATH = _MODELS_DIR / "classifier.pkl"
_ENCODER_PATH = _MODELS_DIR / "label_encoder.pkl"

# ─── Model cache ──────────────────────────────────────────────────────────────
_classifier = None
_label_encoder = None


def reset_models() -> None:
    """
    Reset all module-level model state to initial values.

    Layer 3 (Environment Guard): Ensures clean state between test runs by clearing
    cached models and resetting model name to default. Called by autouse fixture
    in tests/conftest.py to prevent test pollution.
    """
    global _classifier, _label_encoder, _st_model, _ST_MODEL_NAME
    _classifier = None
    _label_encoder = None
    _st_model = None
    _ST_MODEL_NAME = "all-MiniLM-L6-v2"  # Reset to default


def _load_models() -> None:
    global _classifier, _label_encoder, _ST_MODEL_NAME

    missing = [str(p) for p in [_CLASSIFIER_PATH, _ENCODER_PATH] if not p.exists()]
    if missing:
        raise RuntimeError(
            f"Model files not found: {missing}. "
            "Please run notebooks/model_training.py first."
        )

    _classifier = joblib.load(_CLASSIFIER_PATH)
    _label_encoder = joblib.load(_ENCODER_PATH)

    # Layer 1: Validate classifier has required metadata
    if not hasattr(_classifier, "st_model_name_"):
        raise RuntimeError(
            "Classifier missing 'st_model_name_' attribute. "
            "This attribute is required to ensure embedding dimension compatibility. "
            "Retrain the model with: clf.st_model_name_ = 'model-name'"
        )

    _ST_MODEL_NAME = _classifier.st_model_name_
    log.info(f"Models loaded. Embedding model: {_ST_MODEL_NAME}")


def models_loaded() -> bool:
    return all(m is not None for m in [_classifier, _label_encoder])


# ─── predict_role ─────────────────────────────────────────────────────────────
def predict_role(resume_text: str) -> dict:
    """
    Predict the most likely job category for a given resume.

    Pipeline:
      raw text → clean → ST embedding → classifier → category label

    Args:
        resume_text: Raw (uncleaned) resume text.

    Returns:
        dict:
            - predicted_role (str)
            - confidence (str)
            - top_3 (list of {role, confidence})
            - warning (str | None) if confidence < 60%
    """
    if not models_loaded():
        _load_models()

    if not resume_text or not isinstance(resume_text, str):
        raise ValueError("resume_text must be a non-empty string.")

    cleaned = clean_text(resume_text)
    st = _get_st_model(_ST_MODEL_NAME)

    # Encode to 384-dim vector (normalized for cosine compatibility)
    embedding = st.encode(
        [cleaned],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # Layer 2: Validate feature dimension matches classifier expectation
    expected_features = _classifier.n_features_in_
    actual_features = embedding.shape[1]
    if actual_features != expected_features:
        raise ValueError(
            f"Feature dimension mismatch: embedding has {actual_features} features, "
            f"but classifier expects {expected_features} features. "
            f"Verify classifier was trained with embedding model '{_ST_MODEL_NAME}'."
        )

    # Predict
    if hasattr(_classifier, "predict_proba"):
        probabilities = _classifier.predict_proba(embedding)[0]
        predicted_index = int(np.argmax(probabilities))
        confidence = round(float(probabilities[predicted_index]) * 100, 1)

        top3_indices = np.argsort(probabilities)[::-1][:3]
        top_3 = [
            {
                "role": _label_encoder.inverse_transform([i])[0],
                "confidence": f"{round(float(probabilities[i]) * 100, 1)}%",
            }
            for i in top3_indices
        ]
    else:
        decision = _classifier.decision_function(embedding)[0]
        predicted_index = int(np.argmax(decision))
        confidence = round(min(abs(float(decision[predicted_index])) * 10, 100.0), 1)
        top_3 = []

    predicted_label = _classifier.predict(embedding)[0]
    predicted_role = _label_encoder.inverse_transform([predicted_label])[0]

    result = {
        "predicted_role": predicted_role,
        "confidence": f"{confidence}%",
        "top_3": top_3,
    }

    if confidence < 60:
        result["warning"] = (
            "Low confidence — resume may be too general or cross-functional."
        )

    return result


# ─── match_score ──────────────────────────────────────────────────────────────
def match_score(resume_text: str, job_description: str) -> dict:
    """
    Compute how well a resume matches a job description.

    Uses ST semantic similarity for the score and TF-IDF for keyword gap analysis.

    Args:
        resume_text:     Raw resume text.
        job_description: Raw job description text.

    Returns:
        dict:
            - score (str)
            - matching_keywords (list)
            - missing_keywords (list)
            - recommendation (str)
    """
    if not models_loaded():
        _load_models()

    if not resume_text or not isinstance(resume_text, str):
        raise ValueError("resume_text must be a non-empty string.")
    if not job_description or not isinstance(job_description, str):
        raise ValueError("job_description must be a non-empty string.")

    cleaned_resume = clean_text(resume_text)
    cleaned_jd = clean_text(job_description)

    # ── Semantic similarity ───────────────────────────────────────────────────
    st = _get_st_model(_ST_MODEL_NAME)
    embeddings = st.encode(
        [cleaned_resume, cleaned_jd],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    score = round(float(similarity) * 100, 1)

    # ── Keyword gap analysis ──────────────────────────────────────────────────
    local_tfidf = TfidfVectorizer(
        max_features=200,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=1,
    )
    try:
        local_tfidf.fit([cleaned_resume, cleaned_jd])
        jd_keywords = set(local_tfidf.get_feature_names_out())
    except ValueError:
        jd_keywords = set()

    resume_tokens = set(cleaned_resume.split())
    matching_keywords = sorted(jd_keywords & resume_tokens)
    missing_keywords = sorted(jd_keywords - resume_tokens)

    # ── Recommendation ────────────────────────────────────────────────────────
    if score >= 80:
        recommendation = "Strong match — your profile aligns well with this role."
    elif score >= 60:
        recommendation = (
            f"Moderate match — consider adding the {len(missing_keywords)} "
            "missing keywords below to strengthen your application."
        )
    else:
        recommendation = (
            "Weak match — significant skill gaps detected. "
            "Focus on gaining experience in the missing areas."
        )

    return {
        "score": f"{score}%",
        "matching_keywords": matching_keywords,
        "missing_keywords": missing_keywords,
        "recommendation": recommendation,
    }


# ── Auto-load on import ───────────────────────────────────────────────────────
try:
    _load_models()
except RuntimeError:
    pass  # Models not trained yet — loaded lazily on first call
