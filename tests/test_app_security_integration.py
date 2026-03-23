"""
tests/test_app_security_integration.py
--------------------------------------
Tests for security module integration into Flask API.

Covers:
    - API key authentication on protected endpoints
    - Rate limiting behavior
    - Security headers on responses
    - Public endpoints bypass auth
"""

import os
import pytest


@pytest.fixture(autouse=True)
def setup_security_env(monkeypatch):
    """Configure security environment for tests."""
    monkeypatch.setenv("API_KEY_REQUIRED", "true")
    monkeypatch.setenv("API_KEYS", "test_key_123,test_key_456")
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "10")
    monkeypatch.setenv("RATE_LIMIT_WINDOW", "60")

    # Reload security config to pick up new env vars
    import importlib
    import app.security as security_module

    importlib.reload(security_module)


@pytest.fixture
def client(setup_security_env):
    """Flask test client with security enabled."""
    # Must reimport after env setup to get updated config
    import importlib
    import app.app as app_module

    importlib.reload(app_module)

    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as client:
        yield client


@pytest.fixture
def valid_api_key():
    """Return a valid API key for testing."""
    return "test_key_123"


class TestApiKeyAuthentication:
    """Test API key authentication on protected endpoints."""

    def test_predict_without_api_key_returns_401(self, client):
        """Test that /predict endpoint requires API key."""
        response = client.post(
            "/predict", json={"resume_text": "Python developer with 5 years experience"}
        )
        assert response.status_code == 401
        assert "Unauthorized" in response.json.get("error", "")

    def test_predict_with_invalid_api_key_returns_401(self, client):
        """Test that /predict rejects invalid API key."""
        response = client.post(
            "/predict",
            json={"resume_text": "Python developer"},
            headers={"X-API-Key": "invalid_key"},
        )
        assert response.status_code == 401

    def test_predict_with_valid_api_key_succeeds(self, client):
        """Test that /predict works with valid API key."""
        response = client.post(
            "/predict",
            json={"resume_text": "Python developer with 5 years experience in Django"},
            headers={"X-API-Key": "test_key_123"},
        )
        # Should be 200 (success) or 503 (model not loaded) - not 401
        assert response.status_code in [200, 503]

    def test_match_without_api_key_returns_401(self, client):
        """Test that /match endpoint requires API key."""
        response = client.post(
            "/match",
            json={
                "resume_text": "Python developer",
                "job_description": "Looking for Python developer",
            },
        )
        assert response.status_code == 401

    def test_match_with_valid_api_key_succeeds(self, client):
        """Test that /match works with valid API key."""
        response = client.post(
            "/match",
            json={
                "resume_text": "Python developer with Django experience",
                "job_description": "Looking for Python developer",
            },
            headers={"X-API-Key": "test_key_123"},
        )
        assert response.status_code in [200, 400, 503]  # Not 401


class TestPublicEndpoints:
    """Test that public endpoints don't require authentication."""

    def test_health_endpoint_no_auth_required(self, client):
        """Test that /health endpoint doesn't require auth."""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json.get("status") == "ok"


class TestSecurityHeaders:
    """Test that security headers are present on responses."""

    def test_security_headers_on_health(self, client):
        """Test security headers are added to responses."""
        response = client.get("/health")

        assert "X-Frame-Options" in response.headers
        assert response.headers["X-Frame-Options"] == "DENY"

        assert "X-Content-Type-Options" in response.headers
        assert response.headers["X-Content-Type-Options"] == "nosniff"

    def test_security_headers_on_error_response(self, client):
        """Test security headers present even on error responses."""
        response = client.post("/predict", json={"resume_text": "test"})
        # Should be 401 (no auth) but still have security headers
        assert "X-Frame-Options" in response.headers


class TestRateLimiting:
    """Test rate limiting behavior."""

    def test_rate_limit_headers_present(self, client, valid_api_key):
        """Test that rate limit headers are included in response for rate-limited endpoints."""
        # Use /predict endpoint which has @rate_limit decorator
        # Send a valid request with API key to get past auth
        response = client.post(
            "/predict",
            json={"resume_text": "Software engineer with Python experience"},
            headers={"X-API-Key": valid_api_key},
        )

        # Response should include rate limit headers
        assert "X-RateLimit-Limit" in response.headers
        assert "X-RateLimit-Remaining" in response.headers
        assert "X-RateLimit-Reset" in response.headers
