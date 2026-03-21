"""
app/app.py
----------
Flask REST API for the AI Resume Screener.

Endpoints:
    GET  /health        — Health check and model status
    POST /predict       — Predict job category from uploaded PDF
    POST /match         — Match resume against a job description
    POST /batch         — Batch process multiple resumes against a job description

Run locally:
    python app/app.py
"""

import io
import os
import sys
import zipfile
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
def _process_single_resume(file_bytes: bytes, filename: str, job_description: str) -> dict:
    """
    Process a single resume file with error handling.

    Returns:
        dict with processing results or error status.
    """
    result = {
        "filename": filename,
        "predicted_role": None,
        "match_score": None,
        "status": "Success",
        "error": None,
    }

    try:
        # Extract text from PDF
        text = extract_text(file_bytes)
        if not text.strip():
            result["status"] = "Failed to parse"
        else:
            # Predict role
            pred = predict_role(text)
            result["predicted_role"] = pred.get("predicted_role", "Unknown")

            # Calculate match score if job description provided
            if job_description:
                match = match_score(text, job_description)
                score_str = match.get("score", "0%")
                result["match_score"] = float(score_str.replace("%", ""))
    except Exception as e:
        result["status"] = "Failed to parse"
        result["error"] = str(e)

    return result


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


@app.route("/batch", methods=["POST"])
def batch():
    """
    Process multiple resumes against a job description.

    Input (multipart form):
        files:           Multiple PDF resume files (or single ZIP file)
        job_description: Plain text of the job description

    Returns:
        200: {
            "results": [
                {
                    "filename": "resume1.pdf",
                    "predicted_role": "Data Science",
                    "match_score": 85.5,
                    "status": "Success"
                },
                ...
            ],
            "sorted_by_score": [ ... ]  # Same results sorted by match_score desc
        }
        400: {"error": "<reason>"}
        500: {"error": "<reason>"}
    """
    try:
        # Get job description
        jd_text = request.form.get("job_description", "").strip()
        if not jd_text:
            return jsonify({"error": "Provide 'job_description' in form data."}), 400

        results = []

        # Check for ZIP file upload
        if "zip_file" in request.files:
            zip_file = request.files["zip_file"]
            if zip_file and zip_file.filename.lower().endswith(".zip"):
                try:
                    with zipfile.ZipFile(io.BytesIO(zip_file.read())) as zf:
                        for name in zf.namelist():
                            if name.lower().endswith(".pdf"):
                                try:
                                    file_bytes = zf.read(name)
                                    result = _process_single_resume(
                                        file_bytes, name, jd_text
                                    )
                                    results.append(result)
                                except Exception as e:
                                    results.append({
                                        "filename": name,
                                        "predicted_role": None,
                                        "match_score": None,
                                        "status": "Failed to parse",
                                        "error": str(e),
                                    })
                except zipfile.BadZipFile:
                    return jsonify({"error": "Invalid ZIP file."}), 400

        # Check for multiple file uploads
        elif "files" in request.files:
            uploaded_files = request.files.getlist("files")
            for pdf_file in uploaded_files:
                if pdf_file and pdf_file.filename.lower().endswith(".pdf"):
                    try:
                        file_bytes = pdf_file.read()
                        result = _process_single_resume(
                            file_bytes, pdf_file.filename, jd_text
                        )
                        results.append(result)
                    except Exception as e:
                        results.append({
                            "filename": pdf_file.filename,
                            "predicted_role": None,
                            "match_score": None,
                            "status": "Failed to parse",
                            "error": str(e),
                        })

        else:
            return jsonify(
                {"error": "Provide PDF files via 'files' field or a ZIP via 'zip_file'."}
            ), 400

        # Sort by match_score (descending), with N/A scores at the bottom
        def sort_key(r):
            score = r.get("match_score")
            if score is None:
                return -1
            return score

        sorted_results = sorted(
            results, key=sort_key, reverse=True
        )

        return jsonify({
            "results": results,
            "sorted_by_score": sorted_results,
        }), 200

    except Exception as e:
        app.logger.error(f"[/batch] Unexpected error: {e}", exc_info=True)
        return jsonify({"error": "Internal server error. Check server logs."}), 500


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
