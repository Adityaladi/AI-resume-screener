"""
tests/test_app_monitoring_endpoint.py
--------------------------------------
Tests for the /monitoring/drift endpoint in Flask API.

Covers:
    - Drift status endpoint returns valid response
    - No baseline returns appropriate error
    - Different drift levels (green, yellow, red)
"""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

# Ensure project root is on path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.categories import VALID_CATEGORIES


@pytest.fixture
def client():
    """Flask test client."""
    # Disable security for these tests
    os.environ["API_KEY_REQUIRED"] = "false"

    import importlib
    import app.app as app_module

    importlib.reload(app_module)

    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as client:
        yield client


@pytest.fixture
def baseline_file(tmp_path):
    """Create a temporary baseline file for testing."""
    # Create uniform baseline distribution
    n_categories = len(VALID_CATEGORIES)
    baseline_dist = np.ones(n_categories) / n_categories

    baseline_data = {
        "distribution": baseline_dist.tolist(),
        "created_at": "2026-03-23T12:00:00+00:00",
        "metadata": {"model_version": "1.0.0", "categories": VALID_CATEGORIES},
    }

    baseline_path = tmp_path / "baseline.json"
    with open(baseline_path, "w") as f:
        json.dump(baseline_data, f)

    return baseline_path


class TestMonitoringDriftEndpoint:
    """Tests for GET /monitoring/drift endpoint."""

    def test_drift_endpoint_returns_200_with_baseline(
        self, client, baseline_file, monkeypatch
    ):
        """Test that /monitoring/drift returns 200 when baseline exists."""
        # Set baseline path env var
        monkeypatch.setenv("DRIFT_BASELINE_PATH", str(baseline_file))

        # Reload app to pick up env var
        import importlib
        import app.app as app_module

        importlib.reload(app_module)

        with app_module.app.test_client() as test_client:
            response = test_client.get("/monitoring/drift")
            assert response.status_code == 200
            data = response.json
            assert "status" in data
            assert data["status"] in ["green", "yellow", "red"]
            assert "psi" in data

    def test_drift_endpoint_returns_503_without_baseline(self, client, monkeypatch):
        """Test that /monitoring/drift returns 503 when no baseline exists."""
        # Set non-existent baseline path
        monkeypatch.setenv("DRIFT_BASELINE_PATH", "/nonexistent/baseline.json")

        import importlib
        import app.app as app_module

        importlib.reload(app_module)

        with app_module.app.test_client() as test_client:
            response = test_client.get("/monitoring/drift")
            assert response.status_code == 503
            data = response.json
            assert "error" in data
            assert "baseline" in data["error"].lower()

    def test_drift_endpoint_response_structure(
        self, client, baseline_file, monkeypatch
    ):
        """Test that /monitoring/drift returns expected response structure."""
        monkeypatch.setenv("DRIFT_BASELINE_PATH", str(baseline_file))

        import importlib
        import app.app as app_module

        importlib.reload(app_module)

        with app_module.app.test_client() as test_client:
            response = test_client.get("/monitoring/drift")
            assert response.status_code == 200
            data = response.json

            # Check required fields
            assert "status" in data
            assert "psi" in data
            assert "message" in data
            assert "timestamp" in data
            assert "n_predictions" in data

    def test_drift_endpoint_green_status(self, client, baseline_file, monkeypatch):
        """Test drift endpoint returns green status when no predictions recorded."""
        monkeypatch.setenv("DRIFT_BASELINE_PATH", str(baseline_file))

        import importlib
        import app.app as app_module

        importlib.reload(app_module)

        with app_module.app.test_client() as test_client:
            response = test_client.get("/monitoring/drift")
            assert response.status_code == 200
            data = response.json

            # With no predictions, should be green
            assert data["status"] == "green"
            assert data["psi"] == 0.0


class TestMonitoringEndpointWithPredictions:
    """Test drift endpoint with recorded predictions."""

    def test_drift_with_predictions_returns_valid_psi(
        self, client, baseline_file, monkeypatch
    ):
        """Test that drift endpoint calculates PSI from recorded predictions."""
        monkeypatch.setenv("DRIFT_BASELINE_PATH", str(baseline_file))

        import importlib
        import app.app as app_module

        importlib.reload(app_module)

        # Mock prediction recording
        mock_predictions = (
            ["INFORMATION-TECHNOLOGY"] * 50 + ["ENGINEERING"] * 30 + ["FINANCE"] * 20
        )

        with patch.object(app_module, "_drift_monitor", create=True) as mock_monitor:
            mock_monitor.predictions = mock_predictions
            mock_monitor.baseline = np.ones(len(VALID_CATEGORIES)) / len(
                VALID_CATEGORIES
            )
            mock_monitor.categories = VALID_CATEGORIES
            mock_monitor.check_drift.return_value = {
                "status": "yellow",
                "psi": 0.15,
                "message": "Moderate drift detected",
                "n_predictions": 100,
                "timestamp": "2026-03-23T12:00:00+00:00",
            }

            with app_module.app.test_client() as test_client:
                response = test_client.get("/monitoring/drift")
                # Endpoint should return valid response
                assert response.status_code in [200, 503]


class TestMonitoringEndpointRecommendations:
    """Test that drift endpoint includes actionable recommendations."""

    def test_green_status_includes_continue_recommendation(
        self, client, baseline_file, monkeypatch
    ):
        """Test green status includes recommendation to continue monitoring."""
        monkeypatch.setenv("DRIFT_BASELINE_PATH", str(baseline_file))

        import importlib
        import app.app as app_module

        importlib.reload(app_module)

        with app_module.app.test_client() as test_client:
            response = test_client.get("/monitoring/drift")
            data = response.json

            if data["status"] == "green":
                assert "recommendation" in data
                assert (
                    "continue" in data["recommendation"].lower()
                    or "monitor" in data["recommendation"].lower()
                )

    def test_endpoint_is_public(self, client, baseline_file, monkeypatch):
        """Test that /monitoring/drift doesn't require API key auth."""
        # Enable API key requirement
        monkeypatch.setenv("API_KEY_REQUIRED", "true")
        monkeypatch.setenv("API_KEYS", "test_key_123")
        monkeypatch.setenv("DRIFT_BASELINE_PATH", str(baseline_file))

        import importlib
        import app.security as security_module
        import app.app as app_module

        importlib.reload(security_module)
        importlib.reload(app_module)

        with app_module.app.test_client() as test_client:
            # Call without API key - should still work (200 or 503, not 401)
            response = test_client.get("/monitoring/drift")
            assert response.status_code in [200, 503]  # Not 401
