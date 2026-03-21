# ============================================================================
# AI Resume Screener - Production Dockerfile
# Multi-stage build for optimized image size and security
# ============================================================================

# ─── Stage 1: Base Python environment ─────────────────────────────────────────
FROM python:3.12-slim AS base

# Set environment variables
# NLTK_DATA must be set early so all stages know where to find/store NLTK data
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NLTK_DATA=/app/nltk_data

# Create non-root user for security with proper home directory
RUN groupadd -r appuser && useradd -r -g appuser -d /home/appuser -m appuser

# Set working directory
WORKDIR /app


# ─── Stage 2: Dependencies ────────────────────────────────────────────────────
FROM base AS dependencies

# Install build toolchain only in dependencies stage
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
# NOTE: en_core_web_sm is installed from requirements.txt.
# Avoid `python -m spacy download ...` here because that command may fail
# in some environments due to runtime compatibility URL resolution.
# NLTK data is downloaded to $NLTK_DATA (/app/nltk_data) which is accessible by all users
RUN pip install --upgrade pip setuptools wheel && \
    pip install -r requirements.txt && \
    mkdir -p /app/nltk_data && \
    python -c "import nltk; nltk.download('punkt', download_dir='/app/nltk_data'); nltk.download('stopwords', download_dir='/app/nltk_data'); nltk.download('punkt_tab', download_dir='/app/nltk_data')" && \
    python -c "import spacy; nlp = spacy.load('en_core_web_sm'); print('spaCy model ready:', nlp.meta.get('name', 'unknown'))" && \
    apt-get purge -y --auto-remove build-essential && \
    rm -rf /var/lib/apt/lists/*


# ─── Stage 3: Application ─────────────────────────────────────────────────────
# Inherit from dependencies to avoid expensive site-packages copy step.
FROM dependencies AS application

# Copy application code
COPY --chown=appuser:appuser app/ /app/app/
COPY --chown=appuser:appuser utils/ /app/utils/
COPY --chown=appuser:appuser models/classifier.pkl /app/models/classifier.pkl
COPY --chown=appuser:appuser models/label_encoder.pkl /app/models/label_encoder.pkl
COPY --chown=appuser:appuser pyproject.toml /app/

# Create necessary directories and set permissions
# NLTK data directory must be readable by appuser
RUN mkdir -p /app/data /app/logs && \
    chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Expose port
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:5000/health', timeout=5)"

# Default environment variables (override in docker-compose or runtime)
ENV PORT=5000 \
    FLASK_DEBUG=false \
    API_KEY_REQUIRED=true \
    RATE_LIMIT_ENABLED=true \
    RATE_LIMIT_REQUESTS=100 \
    RATE_LIMIT_WINDOW=60 \
    WORKERS=4 \
    TIMEOUT=120

# Run with gunicorn for production
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers ${WORKERS} --timeout ${TIMEOUT} --access-logfile - --error-logfile - app.app:app"]


# ─── Stage 4: Development ─────────────────────────────────────────────────────
FROM application AS development

# Switch back to root to install dev dependencies
USER root

# Install development dependencies
RUN pip install pytest pytest-cov pytest-xdist pytest-timeout

# Copy test files
COPY --chown=appuser:appuser tests/ /app/tests/

# Switch back to non-root user
USER appuser

# Override CMD for development (Flask development server)
CMD ["python", "app/app.py"]


# ─── Stage 5: Testing ─────────────────────────────────────────────────────────
FROM development AS testing

# Run tests during build (optional - can be disabled)
RUN pytest tests/ -v --tb=short || true

# Default command runs tests
CMD ["pytest", "tests/", "-v", "--cov=app", "--cov=utils", "--cov-report=term-missing"]
