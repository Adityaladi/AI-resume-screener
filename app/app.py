"""
app/app.py
----------
Flask REST API for the AI Resume Screener.

Endpoints:
    GET  /health            — Health check and model status
    POST /predict           — Predict job category from uploaded PDF
    POST /match             — Match resume against a job description
    POST /batch             — Batch process multiple resumes against a job description
    GET  /monitoring/drift  — Get drift monitoring status (PSI-based)

Run locally:
    python app/app.py
"""

import atexit
import io
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path

from flask import Flask, request, jsonify
from flask_cors import CORS

# Ensure project root is on the path (works regardless of cwd)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.parser import extract_text
from utils.screener import (
    predict_role,
    match_score,
    models_loaded,
    _ST_MODEL_NAME,
    _classifier,
)

# Import security module
from app.security import init_security, require_api_key, rate_limit

# Import monitoring module
from app.monitoring import DriftMonitor

# Import categories config
from config.categories import VALID_CATEGORIES

# ─── App setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)  # Allow cross-origin requests for Streamlit / HF Spaces

# Max upload size: 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Initialize security (API key auth, rate limiting, security headers)
init_security(app)

# ─── Drift Monitoring Configuration ───────────────────────────────────────────
# Baseline file path (configurable via env var)
DRIFT_BASELINE_PATH = Path(
    os.environ.get("DRIFT_BASELINE_PATH", PROJECT_ROOT / "models" / "baseline.json")
)

# Global drift monitor instance
_drift_monitor = DriftMonitor(categories=VALID_CATEGORIES)

# ─── Inference timeout configuration ──────────────────────────────────────────
INFERENCE_TIMEOUT_SECONDS = 30
_inference_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="inference")


def _shutdown_executor():
    """Clean shutdown of thread pool executor on application exit."""
    _inference_executor.shutdown(wait=False, cancel_futures=True)


atexit.register(_shutdown_executor)


def _run_with_timeout(func, *args, timeout: int = INFERENCE_TIMEOUT_SECONDS):
    """
    Run a function with a timeout to prevent hung inference.

    Args:
        func: Function to execute
        *args: Arguments to pass to function
        timeout: Timeout in seconds (default: INFERENCE_TIMEOUT_SECONDS)

    Returns:
        Function result

    Raises:
        TimeoutError: If function exceeds timeout
    """
    future = _inference_executor.submit(func, *args)
    try:
        return future.result(timeout=timeout)
    except FuturesTimeoutError:
        future.cancel()
        raise TimeoutError(
            f"ML inference timed out after {timeout}s. "
            "The input may be too complex or the server is overloaded."
        )


# ─── Helper ───────────────────────────────────────────────────────────────────
def _process_single_resume(
    file_bytes: bytes, filename: str, job_description: str
) -> dict:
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
            # Predict role (with timeout)
            pred = _run_with_timeout(predict_role, text)
            predicted_role = pred.get("predicted_role", "Unknown")
            result["predicted_role"] = predicted_role

            # Record prediction for drift monitoring
            if predicted_role != "Unknown":
                _drift_monitor.record_prediction(predicted_role)

            # Calculate match score if job description provided (with timeout)
            if job_description:
                match = _run_with_timeout(match_score, text, job_description)
                score_str = match.get("score", "0%")
                result["match_score"] = float(score_str.replace("%", ""))
    except TimeoutError as te:
        result["status"] = "Timeout"
        result["error"] = str(te)
    except Exception as e:
        result["status"] = "Failed to parse"
        result["error"] = str(e)

    return result


def _make_failed_result(filename: str, error: Exception) -> dict:
    """Create a failure result dict for batch processing errors."""
    return {
        "filename": filename,
        "predicted_role": None,
        "match_score": None,
        "status": "Failed to parse",
        "error": str(error),
    }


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

    raise ValueError(
        "Provide a PDF file (field: 'file') or JSON body with 'resume_text'."
    )


# ─── Routes ───────────────────────────────────────────────────────────────────


@app.route("/health", methods=["GET"])
def health():
    """
    Health check endpoint with model versioning information.

    Returns:
        200 OK with model status and version info.
    """
    is_loaded = models_loaded()

    # Build response with model versioning info
    response = {
        "status": "ok",
        "model": "loaded" if is_loaded else "not loaded — run model_training.py",
    }

    # Add model versioning details if models are loaded
    if is_loaded:
        response["model_info"] = {
            "embedding_model": _ST_MODEL_NAME,
            "classifier_type": type(_classifier).__name__ if _classifier else "unknown",
        }
        # Include training metadata if available
        if _classifier and hasattr(_classifier, "st_model_name_"):
            response["model_info"]["trained_with_embedding"] = (
                _classifier.st_model_name_
            )

    return jsonify(response), 200


@app.route("/predict", methods=["POST"])
@rate_limit
@require_api_key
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
        result = _run_with_timeout(predict_role, resume_text)

        # Record prediction for drift monitoring
        if "predicted_role" in result:
            record_prediction(result["predicted_role"])

        return jsonify(result), 200

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except TimeoutError as te:
        app.logger.warning(f"[/predict] Inference timeout: {te}")
        return jsonify({"error": str(te)}), 504
    except RuntimeError as re:
        return jsonify({"error": str(re)}), 503
    except Exception as e:
        app.logger.error(f"[/predict] Unexpected error: {e}", exc_info=True)
        return jsonify({"error": "Internal server error. Check server logs."}), 500


@app.route("/match", methods=["POST"])
@rate_limit
@require_api_key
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
            data = request.get_json(silent=True, force=True) or {}
            jd_text = data.get("job_description", "").strip()
        else:
            jd_text = ""

        if not jd_text:
            return jsonify(
                {"error": "Provide 'job_description' in form data or JSON body."}
            ), 400

        result = _run_with_timeout(match_score, resume_text, jd_text)
        return jsonify(result), 200

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except TimeoutError as te:
        app.logger.warning(f"[/match] Inference timeout: {te}")
        return jsonify({"error": str(te)}), 504
    except RuntimeError as re:
        return jsonify({"error": str(re)}), 503
    except Exception as e:
        app.logger.error(f"[/match] Unexpected error: {e}", exc_info=True)
        return jsonify({"error": "Internal server error. Check server logs."}), 500


@app.route("/batch", methods=["POST"])
@rate_limit
@require_api_key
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
                                    results.append(_make_failed_result(name, e))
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
                        results.append(_make_failed_result(pdf_file.filename, e))

        else:
            return jsonify(
                {
                    "error": "Provide PDF files via 'files' field or a ZIP via 'zip_file'."
                }
            ), 400

        # Sort by match_score (descending), with N/A scores at the bottom
        def sort_key(r):
            score = r.get("match_score")
            if score is None:
                return -1
            return score

        sorted_results = sorted(results, key=sort_key, reverse=True)

        return jsonify(
            {
                "results": results,
                "sorted_by_score": sorted_results,
            }
        ), 200

    except Exception as e:
        app.logger.error(f"[/batch] Unexpected error: {e}", exc_info=True)
        return jsonify({"error": "Internal server error. Check server logs."}), 500


# ─── Monitoring Routes ────────────────────────────────────────────────────────


@app.route("/monitoring/drift", methods=["GET"])
def monitoring_drift():
    """
    Get drift monitoring status with PSI calculation.

    Returns 200 with drift report (status, psi, recommendation) or 503 if no baseline.
    """
    try:
        # Try to load baseline if not already loaded
        if _drift_monitor.baseline is None:
            baseline_loaded = _drift_monitor.load_baseline(DRIFT_BASELINE_PATH)
            if not baseline_loaded:
                return jsonify(
                    {
                        "error": f"No baseline found at {DRIFT_BASELINE_PATH}. "
                        "Run model training to generate a baseline.",
                        "baseline_path": str(DRIFT_BASELINE_PATH),
                    }
                ), 503

        # Check drift
        report = _drift_monitor.check_drift()

        # Ensure timestamp is present (may be missing when no predictions)
        if "timestamp" not in report:
            from datetime import datetime, timezone

            report["timestamp"] = datetime.now(timezone.utc).isoformat()

        # Add recommendation based on status
        recommendations = {
            "green": "Continue monitoring. Model performance is stable.",
            "yellow": "Monitor closely. Consider investigating recent data patterns.",
            "red": "Action required. Consider retraining the model with recent data.",
        }
        report["recommendation"] = recommendations.get(
            report["status"], "Unknown status"
        )

        return jsonify(report), 200

    except Exception as e:
        app.logger.error(f"[/monitoring/drift] Error: {e}", exc_info=True)
        return jsonify({"error": "Internal server error. Check server logs."}), 500


def record_prediction(predicted_role: str) -> None:
    """
    Record a prediction for drift monitoring.

    Called internally after each prediction to track distribution.

    Args:
        predicted_role: The predicted job category
    """
    if _drift_monitor is not None:
        _drift_monitor.record_prediction(predicted_role)


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
