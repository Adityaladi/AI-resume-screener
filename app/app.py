"""
app/app.py
----------
Flask REST API for the AI Resume Screener.

Endpoints:
    GET  /health        — Health check and model status
    POST /predict       — Predict job category from uploaded PDF
    POST /match         — Match resume against a job description

Run locally:
    python app/app.py
"""

import os
import sys
from pathlib import Path

from flask import Flask, request, jsonify
from flask_cors import CORS

# Ensure project root is on the path (works regardless of cwd)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.parser import extract_text
from utils.screener import predict_role, match_score, models_loaded

# ─── App setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)  # Allow cross-origin requests for Streamlit / HF Spaces

# Max upload size: 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# ─── Helper ───────────────────────────────────────────────────────────────────
def _get_resume_text_from_request() -> str:
    """
    Extract resume text from the current request.
    Supports:
      1. Multipart form with a PDF file (field name: 'file')
      2. JSON body with key 'resume_text'

    Returns:
        Extracted plain text.

    Raises:
        ValueError: If no usable resume source is found.
    """
    # Check for PDF upload
    if "file" in request.files:
        pdf_file = request.files["file"]
        if pdf_file.filename == "":
            raise ValueError("No file selected.")
        if not pdf_file.filename.lower().endswith(".pdf"):
            raise ValueError("Only PDF files are supported.")
        text = extract_text(pdf_file)
        if not text.strip():
            raise ValueError("Could not extract text from PDF. Is it a scanned image?")
        return text

    # Fall back to JSON body
    data = request.get_json(silent=True) or {}
    if "resume_text" in data and data["resume_text"].strip():
        return data["resume_text"]

    raise ValueError("Provide a PDF file (field: 'file') or JSON body with 'resume_text'.")


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    """
    Health check endpoint.

    Returns:
        200 OK with model status.
    """
    return jsonify({
        "status": "ok",
        "model": "loaded" if models_loaded() else "not loaded — run model_training.py",
    }), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict the job category for an uploaded resume.

    Input (multipart form):
        file: PDF resume file

    Returns:
        200: {"predicted_role": "Data Science", "confidence": "87.0%"}
        400: {"error": "<reason>"}
        500: {"error": "<reason>"}
    """
    try:
        resume_text = _get_resume_text_from_request()
        result = predict_role(resume_text)
        return jsonify(result), 200

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except RuntimeError as re:
        return jsonify({"error": str(re)}), 503
    except Exception as e:
        app.logger.error(f"[/predict] Unexpected error: {e}", exc_info=True)
        return jsonify({"error": "Internal server error. Check server logs."}), 500


@app.route("/match", methods=["POST"])
def match():
    """
    Compute how well a resume matches a job description.

    Input options:
        Option A — Multipart form:
            file:            PDF resume file
            job_description: Plain text of the job description

        Option B — JSON body:
            resume_text:     Resume as plain text
            job_description: Job description as plain text

    Returns:
        200: {
            "score": "78.5%",
            "matching_keywords": [...],
            "missing_keywords":  [...]
        }
        400: {"error": "<reason>"}
        500: {"error": "<reason>"}
    """
    try:
        resume_text = _get_resume_text_from_request()

        # Get job description from form OR JSON
        if request.form.get("job_description"):
            jd_text = request.form["job_description"]
        elif request.get_json(silent=True, force=True):
            data    = request.get_json(silent=True, force=True) or {}
            jd_text = data.get("job_description", "").strip()
        else:
            jd_text = ""

        if not jd_text:
            return jsonify({"error": "Provide 'job_description' in form data or JSON body."}), 400

        result = match_score(resume_text, jd_text)
        return jsonify(result), 200

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except RuntimeError as re:
        return jsonify({"error": str(re)}), 503
    except Exception as e:
        app.logger.error(f"[/match] Unexpected error: {e}", exc_info=True)
        return jsonify({"error": "Internal server error. Check server logs."}), 500


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
