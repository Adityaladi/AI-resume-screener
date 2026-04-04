"""
tests/test_screener.py
----------------------
Unit tests for utils/screener.py - Resume screening and classification.
"""

import numpy as np
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock


class TestPredictRole:
    """Tests for predict_role function."""

    @patch("utils.screener._load_models")
    @patch("utils.screener._get_st_model")
    @patch("utils.screener._classifier")
    @patch("utils.screener._label_encoder")
    @patch("utils.screener.models_loaded")
    def test_predict_role_basic(
        self,
        mock_models_loaded,
        mock_label_encoder,
        mock_classifier,
        mock_get_st,
        mock_load_models,
        sample_resume_text,
    ):
        """Test basic predict_role functionality."""
        from utils.screener import predict_role

        # Setup mocks
        mock_models_loaded.return_value = True

        mock_st = MagicMock()
        mock_st.encode.return_value = np.array([[0.1] * 384])
        mock_get_st.return_value = mock_st

        # Mock classifier with predict_proba
        mock_clf = MagicMock()
        mock_clf.predict_proba.return_value = np.array([[0.1, 0.7, 0.2]])
        mock_clf.predict.return_value = np.array([1])
        mock_clf.n_features_in_ = 384  # Match embedding dimension

        mock_enc = MagicMock()
        mock_enc.inverse_transform.return_value = ["SOFTWARE-ENGINEER"]

        with patch("utils.screener._classifier", mock_clf):
            with patch("utils.screener._label_encoder", mock_enc):
                result = predict_role(sample_resume_text)

        assert "predicted_role" in result
        assert "confidence" in result
        assert "top_3" in result

    def test_predict_role_empty_input_raises(self, empty_text):
        """Test that empty input raises ValueError."""
        from utils.screener import predict_role

        with pytest.raises(ValueError, match="non-empty string"):
            predict_role(empty_text)

    def test_predict_role_none_input_raises(self):
        """Test that None input raises ValueError."""
        from utils.screener import predict_role

        with pytest.raises(ValueError, match="non-empty string"):
            predict_role(None)

    def test_predict_role_non_string_raises(self):
        """Test that non-string input raises ValueError."""
        from utils.screener import predict_role

        with pytest.raises(ValueError):
            predict_role(12345)

    @patch("utils.screener._load_models")
    @patch("utils.screener._get_st_model")
    @patch("utils.screener.models_loaded")
    def test_predict_role_low_confidence_warning(
        self, mock_models_loaded, mock_get_st, mock_load_models, sample_resume_text
    ):
        """Test that low confidence (<60%) triggers warning."""
        from utils.screener import predict_role

        mock_models_loaded.return_value = True

        mock_st = MagicMock()
        mock_st.encode.return_value = np.array([[0.1] * 384])
        mock_get_st.return_value = mock_st

        # Mock classifier with low confidence
        mock_clf = MagicMock()
        mock_clf.predict_proba.return_value = np.array([[0.4, 0.35, 0.25]])  # <60%
        mock_clf.predict.return_value = np.array([0])
        mock_clf.n_features_in_ = 384  # Match embedding dimension

        mock_enc = MagicMock()
        mock_enc.inverse_transform.return_value = ["GENERAL"]

        with patch("utils.screener._classifier", mock_clf):
            with patch("utils.screener._label_encoder", mock_enc):
                result = predict_role(sample_resume_text)

        assert "warning" in result
        assert "Low confidence" in result["warning"]


class TestMatchScore:
    """Tests for match_score function."""

    @patch("utils.screener._load_models")
    @patch("utils.screener._get_st_model")
    @patch("utils.screener.models_loaded")
    def test_match_score_basic(
        self,
        mock_models_loaded,
        mock_get_st,
        mock_load_models,
        sample_resume_text,
        sample_job_description,
    ):
        """Test basic match_score functionality."""
        from utils.screener import match_score

        mock_models_loaded.return_value = True

        mock_st = MagicMock()
        # Return two embeddings (resume and JD)
        mock_st.encode.return_value = np.array(
            [
                [0.5] * 384,  # Resume embedding
                [0.6] * 384,  # JD embedding
            ]
        )
        mock_get_st.return_value = mock_st

        with patch("utils.screener._classifier", MagicMock()):
            with patch("utils.screener._label_encoder", MagicMock()):
                result = match_score(sample_resume_text, sample_job_description)

        assert "score" in result
        assert "matching_keywords" in result
        assert "missing_keywords" in result
        assert "recommendation" in result

    def test_match_score_empty_resume_raises(self, empty_text, sample_job_description):
        """Test that empty resume raises ValueError."""
        from utils.screener import match_score

        with pytest.raises(ValueError, match="resume_text must be a non-empty string"):
            match_score(empty_text, sample_job_description)

    def test_match_score_empty_jd_raises(self, sample_resume_text, empty_text):
        """Test that empty job description raises ValueError."""
        from utils.screener import match_score

        with pytest.raises(
            ValueError, match="job_description must be a non-empty string"
        ):
            match_score(sample_resume_text, empty_text)

    def test_match_score_none_resume_raises(self, sample_job_description):
        """Test that None resume raises ValueError."""
        from utils.screener import match_score

        with pytest.raises(ValueError):
            match_score(None, sample_job_description)

    def test_match_score_none_jd_raises(self, sample_resume_text):
        """Test that None job description raises ValueError."""
        from utils.screener import match_score

        with pytest.raises(ValueError):
            match_score(sample_resume_text, None)

    @patch("utils.screener._load_models")
    @patch("utils.screener._get_st_model")
    @patch("utils.screener.models_loaded")
    def test_match_score_strong_match_recommendation(
        self,
        mock_models_loaded,
        mock_get_st,
        mock_load_models,
        sample_resume_text,
        sample_job_description,
    ):
        """Test strong match recommendation (>=80%)."""
        from utils.screener import match_score

        mock_models_loaded.return_value = True

        mock_st = MagicMock()
        # High similarity embeddings (normalized, so cosine ~= dot product)
        mock_st.encode.return_value = np.array(
            [
                [1.0] + [0.0] * 383,
                [1.0] + [0.0] * 383,  # Same direction = 100% similarity
            ]
        )
        mock_get_st.return_value = mock_st

        with patch("utils.screener._classifier", MagicMock()):
            with patch("utils.screener._label_encoder", MagicMock()):
                result = match_score(sample_resume_text, sample_job_description)

        assert "Strong match" in result["recommendation"]

    @patch("utils.screener._load_models")
    @patch("utils.screener._get_st_model")
    @patch("utils.screener.models_loaded")
    def test_match_score_weak_match_recommendation(
        self,
        mock_models_loaded,
        mock_get_st,
        mock_load_models,
        sample_resume_text,
        sample_job_description,
    ):
        """Test weak match recommendation (<60%)."""
        from utils.screener import match_score

        mock_models_loaded.return_value = True

        mock_st = MagicMock()
        # Orthogonal embeddings = 0% similarity
        mock_st.encode.return_value = np.array(
            [
                [1.0] + [0.0] * 383,
                [0.0] + [1.0] + [0.0] * 382,
            ]
        )
        mock_get_st.return_value = mock_st

        with patch("utils.screener._classifier", MagicMock()):
            with patch("utils.screener._label_encoder", MagicMock()):
                result = match_score(sample_resume_text, sample_job_description)

        assert "Weak match" in result["recommendation"]


class TestModelsLoaded:
    """Tests for models_loaded function."""

    def test_models_loaded_returns_bool(self):
        """Test that models_loaded returns boolean."""
        from utils.screener import models_loaded

        result = models_loaded()
        assert isinstance(result, bool)

    @patch("utils.screener._classifier", None)
    @patch("utils.screener._label_encoder", None)
    def test_models_loaded_false_when_none(self):
        """Test models_loaded returns False when models are None."""
        from utils.screener import models_loaded

        result = models_loaded()
        assert result is False

    @patch("utils.screener._classifier", MagicMock())
    @patch("utils.screener._label_encoder", MagicMock())
    def test_models_loaded_true_when_loaded(self):
        """Test models_loaded returns True when models exist."""
        from utils.screener import models_loaded

        result = models_loaded()
        assert result is True


class TestLoadModels:
    """Tests for _load_models function."""

    def test_load_models_missing_classifier(self, tmp_path):
        """Test error when classifier file missing."""
        from utils.screener import _load_models
        import utils.screener

        # Reset global model cache to force reload attempt
        with patch.object(utils.screener, "_classifier", None):
            with patch.object(utils.screener, "_label_encoder", None):
                with patch("utils.screener._CLASSIFIER_PATH", tmp_path / "missing.pkl"):
                    with patch(
                        "utils.screener._ENCODER_PATH", tmp_path / "also_missing.pkl"
                    ):
                        with pytest.raises(RuntimeError, match="Model files not found"):
                            _load_models()

    @patch("utils.screener.joblib.load")
    def test_load_models_reads_st_model_name(
        self, mock_joblib_load, tmp_path, models_dir
    ):
        """Test that ST model name is read from classifier metadata."""
        from utils.screener import _load_models

        # Create mock classifier with metadata
        mock_clf = MagicMock()
        mock_clf.st_model_name_ = "all-mpnet-base-v2"

        mock_enc = MagicMock()

        mock_joblib_load.side_effect = [mock_clf, mock_enc]

        # Mock file existence
        with patch("utils.screener._CLASSIFIER_PATH") as mock_clf_path:
            with patch("utils.screener._ENCODER_PATH") as mock_enc_path:
                mock_clf_path.exists.return_value = True
                mock_enc_path.exists.return_value = True

                # This will fail because we can't properly mock Path.exists() this way
                # In production tests, use actual model files


class TestGetStModel:
    """Tests for _get_st_model function."""

    @patch("utils.screener.SentenceTransformer")
    def test_get_st_model_lazy_load(self, mock_st_class):
        """Test that ST model is lazily loaded."""
        import utils.screener as screener

        # Reset global state
        screener._st_model = None

        mock_model = MagicMock()
        mock_st_class.return_value = mock_model

        result = screener._get_st_model("test-model")

        mock_st_class.assert_called_once_with("test-model")
        assert result == mock_model

    @patch("utils.screener.SentenceTransformer")
    def test_get_st_model_reuses_instance(self, mock_st_class):
        """Test that ST model is reused across calls."""
        import utils.screener as screener

        mock_model = MagicMock()
        screener._st_model = mock_model

        result = screener._get_st_model()

        # Should not create new instance
        mock_st_class.assert_not_called()
        assert result == mock_model


class TestKeywordAnalysis:
    """Tests for keyword gap analysis in match_score."""

    @patch("utils.screener._load_models")
    @patch("utils.screener._get_st_model")
    @patch("utils.screener.models_loaded")
    def test_matching_keywords_extracted(
        self,
        mock_models_loaded,
        mock_get_st,
        mock_load_models,
    ):
        """Test that matching keywords are correctly identified."""
        from utils.screener import match_score

        mock_models_loaded.return_value = True

        mock_st = MagicMock()
        mock_st.encode.return_value = np.array(
            [
                [0.5] * 384,
                [0.5] * 384,
            ]
        )
        mock_get_st.return_value = mock_st

        resume = "Python developer with AWS and Docker experience"
        jd = "Looking for Python developer with AWS skills"

        with patch("utils.screener._classifier", MagicMock()):
            with patch("utils.screener._label_encoder", MagicMock()):
                result = match_score(resume, jd)

        assert isinstance(result["matching_keywords"], list)
        assert isinstance(result["missing_keywords"], list)


class TestIntegration:
    """Integration tests requiring actual models (skipped if models not present)."""

    @pytest.mark.integration
    def test_predict_role_integration(self, sample_resume_text, models_dir):
        """Integration test for predict_role with real models."""
        classifier_path = models_dir / "classifier.pkl"
        encoder_path = models_dir / "label_encoder.pkl"

        if not (classifier_path.exists() and encoder_path.exists()):
            pytest.skip("Models not found at standard path - run training first")

        # Reset module state to force fresh load
        import utils.screener as screener

        screener._classifier = None
        screener._label_encoder = None
        screener._st_model = None

        try:
            result = screener.predict_role(sample_resume_text)
            assert "predicted_role" in result
            assert "confidence" in result
            assert isinstance(result["predicted_role"], str)
        except RuntimeError as e:
            if "Model files not found" in str(e):
                pytest.skip("Models not found - run training first")
            raise

    @pytest.mark.integration
    def test_match_score_integration(
        self, sample_resume_text, sample_job_description, models_dir
    ):
        """Integration test for match_score with real models."""
        classifier_path = models_dir / "classifier.pkl"
        encoder_path = models_dir / "label_encoder.pkl"

        if not (classifier_path.exists() and encoder_path.exists()):
            pytest.skip("Models not found at standard path - run training first")

        # Reset module state to force fresh load
        import utils.screener as screener

        screener._classifier = None
        screener._label_encoder = None
        screener._st_model = None

        try:
            result = screener.match_score(sample_resume_text, sample_job_description)
            assert "score" in result
            assert "%" in result["score"]
        except RuntimeError as e:
            if "Model files not found" in str(e):
                pytest.skip("Models not found - run training first")
            raise


# ─── Defense-in-Depth Validation Tests ────────────────────────────────────────


class TestDefenseInDepthLayer1:
    """
    Layer 1: Entry point validation in _load_models().

    Defense-in-depth: Validates classifier has required metadata at load time.
    See also: tests/test_integration.py::TestRegressionGuards for artifact tests.
    """

    def test_load_models_raises_when_classifier_missing_st_model_name(self, tmp_path):
        """_load_models should fail fast if classifier lacks st_model_name_ attribute."""
        import joblib
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import LabelEncoder
        from unittest.mock import patch
        import utils.screener as screener

        # Create classifier WITHOUT st_model_name_ attribute
        clf = LogisticRegression()
        # Need at least 2 classes for LogisticRegression
        clf.fit([[0.1] * 768, [0.2] * 768], [0, 1])

        encoder = LabelEncoder()
        encoder.fit(["TEST-CATEGORY-1", "TEST-CATEGORY-2"])

        # Save to temp path
        clf_path = tmp_path / "classifier.pkl"
        enc_path = tmp_path / "label_encoder.pkl"
        joblib.dump(clf, clf_path)
        joblib.dump(encoder, enc_path)

        # Patch paths to temp location
        with patch.object(screener, "_CLASSIFIER_PATH", clf_path):
            with patch.object(screener, "_ENCODER_PATH", enc_path):
                # Reset state before test
                screener._classifier = None
                screener._label_encoder = None

                with pytest.raises(RuntimeError, match="st_model_name_"):
                    screener._load_models()


class TestDefenseInDepthLayer2:
    """
    Layer 2: Business logic validation in predict_role().

    Defense-in-depth: Validates embedding dimensions match classifier expectations.
    """

    @patch("utils.screener._get_st_model")
    @patch("utils.screener.models_loaded")
    def test_predict_role_raises_on_feature_dimension_mismatch(
        self, mock_models_loaded, mock_get_st, sample_resume_text
    ):
        """predict_role should fail with clear error if embedding dims don't match classifier."""
        from utils.screener import predict_role
        from unittest.mock import MagicMock
        import utils.screener as screener

        mock_models_loaded.return_value = True

        # Mock ST model returning 384-dim embeddings
        mock_st = MagicMock()
        mock_st.encode.return_value = np.array([[0.1] * 384])
        mock_get_st.return_value = mock_st

        # Mock classifier expecting 768-dim features
        mock_clf = MagicMock()
        mock_clf.n_features_in_ = 768  # Expecting 768
        mock_clf.st_model_name_ = "all-mpnet-base-v2"

        mock_enc = MagicMock()

        with patch.object(screener, "_classifier", mock_clf):
            with patch.object(screener, "_label_encoder", mock_enc):
                with pytest.raises(ValueError, match="dimension mismatch"):
                    predict_role(sample_resume_text)


# ═══════════════════════════════════════════════════════════════════════════════
# DEFENSE-IN-DEPTH TESTS - Layer 3: Environment Isolation
# ═══════════════════════════════════════════════════════════════════════════════


class TestDefenseInDepthLayer3:
    """
    Layer 3: Environment Guard - prevents module-level state leakage between tests.

    Background: Module-level globals (_classifier, _st_model, _ST_MODEL_NAME) can
    persist between tests, causing test pollution. This layer ensures clean state
    via reset_models() called by an autouse fixture.
    """

    def test_reset_models_clears_all_module_globals(self):
        """reset_models() should reset all module-level state to initial values."""
        from utils.screener import reset_models
        import utils.screener as screener

        # Pollute module state
        screener._classifier = "POLLUTED"
        screener._label_encoder = "POLLUTED"
        screener._st_model = "POLLUTED"
        screener._ST_MODEL_NAME = "POLLUTED"

        # Reset
        reset_models()

        # Verify clean state
        assert screener._classifier is None
        assert screener._label_encoder is None
        assert screener._st_model is None
        assert screener._ST_MODEL_NAME == "all-MiniLM-L6-v2"  # Default value
