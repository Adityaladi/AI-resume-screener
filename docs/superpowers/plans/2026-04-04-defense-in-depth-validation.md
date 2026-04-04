# Defense-in-Depth Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add defense-in-depth validation layers 1-3 to `utils/screener.py` to make the root causes of the original test failures structurally impossible to recur.

**Architecture:** Validation at three layers: (1) Entry point in `_load_models()` validates `st_model_name_` attribute exists with meaningful error, (2) Business logic in `predict_role()` validates feature dimensions match before prediction, (3) Environment guard via autouse fixture resets module state between tests.

**Tech Stack:** Python 3.x, pytest, joblib, numpy, sentence-transformers

**Spec:** `docs/superpowers/specs/2026-04-04-defense-in-depth-validation.md`

---

## File Structure

| File | Responsibility | Changes |
|------|---------------|---------|
| `utils/screener.py` | Core screening logic | Add Layer 1-2 validation, add `reset_models()` function |
| `tests/test_screener.py` | Unit tests for screener module | Add `TestDefenseInDepthLayer*` classes (mocked tests) |
| `tests/conftest.py` | Shared fixtures | Add autouse `reset_screener_state` fixture |
| `tests/test_integration.py` | Integration tests | Keep existing `TestRegressionGuards`, add cross-reference docstring |

---

## Task 1: Layer 1 - Entry Point Validation in `_load_models()`

**Files:**
- Create test: `tests/test_screener.py` (add `TestDefenseInDepthLayer1` class)
- Modify: `utils/screener.py:53-70` (`_load_models` function)

- [ ] **Step 1: Write failing test for missing `st_model_name_` validation**

```python
import pytest
import numpy as np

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
        clf.fit([[0.1] * 768], [0])  # Minimal fit to make it valid

        encoder = LabelEncoder()
        encoder.fit(["TEST-CATEGORY"])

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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_screener.py::TestDefenseInDepthLayer1::test_load_models_raises_when_classifier_missing_st_model_name -v
```

Expected: FAIL — `RuntimeError` not raised because validation doesn't exist yet

- [ ] **Step 3: Implement Layer 1 validation in `_load_models()`**

In `utils/screener.py`, modify `_load_models()` function (around lines 63-70):

```python
def _load_models() -> None:
    global _classifier, _label_encoder, _ST_MODEL_NAME

    missing = [str(p) for p in [_CLASSIFIER_PATH, _ENCODER_PATH] if not p.exists()]
    if missing:
        raise RuntimeError(
            f"Model files not found: {missing}. "
            "Please run notebooks/model_training.py first."
        )

    _classifier    = joblib.load(_CLASSIFIER_PATH)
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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_screener.py::TestDefenseInDepthLayer1::test_load_models_raises_when_classifier_missing_st_model_name -v
```

Expected: PASS

- [ ] **Step 5: Run all tests to verify no regressions**

```bash
pytest -v --tb=short
```

Expected: All 312+ tests pass

- [ ] **Step 6: Commit**

```bash
git add tests/test_screener.py utils/screener.py
git commit -m "feat: add Layer 1 defense-in-depth validation for st_model_name_"
```

---

## Task 2: Layer 2 - Business Logic Validation in `predict_role()`

**Files:**
- Modify: `tests/test_screener.py` (add `TestDefenseInDepthLayer2` class)
- Modify: `utils/screener.py:78-143` (`predict_role` function)

- [ ] **Step 1: Write failing test for feature dimension mismatch**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_screener.py::TestDefenseInDepthLayer2::test_predict_role_raises_on_feature_dimension_mismatch -v
```

Expected: FAIL — `ValueError` not raised, sklearn raises confusing error instead

- [ ] **Step 3: Implement Layer 2 validation in `predict_role()`**

In `utils/screener.py`, modify `predict_role()` after embedding generation (around lines 105-109):

```python
def predict_role(resume_text: str) -> dict:
    """...(existing docstring)..."""
    if not models_loaded():
        _load_models()

    if not resume_text or not isinstance(resume_text, str):
        raise ValueError("resume_text must be a non-empty string.")

    cleaned   = clean_text(resume_text)
    st        = _get_st_model(_ST_MODEL_NAME)

    embedding = st.encode(
        [cleaned],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # Layer 2: Validate embedding dimensions match classifier
    embedding_dim = embedding.shape[1]
    expected_dim = getattr(_classifier, "n_features_in_", None)
    if expected_dim is not None and embedding_dim != expected_dim:
        raise ValueError(
            f"Embedding dimension mismatch: got {embedding_dim}-dim embeddings "
            f"but classifier expects {expected_dim} features. "
            f"Current embedding model: {_ST_MODEL_NAME}. "
            f"Classifier was trained with: {getattr(_classifier, 'st_model_name_', 'unknown')}"
        )

    # ... rest of prediction code unchanged ...
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_screener.py::TestDefenseInDepthLayer2::test_predict_role_raises_on_feature_dimension_mismatch -v
```

Expected: PASS

- [ ] **Step 5: Run all tests to verify no regressions**

```bash
pytest -v --tb=short
```

Expected: All tests pass

- [ ] **Step 6: Commit**

```bash
git add tests/test_screener.py utils/screener.py
git commit -m "feat: add Layer 2 defense-in-depth validation for embedding dimensions"
```

---

## Task 3: Layer 3 - Environment Guard with `reset_models()` and Autouse Fixture

**Files:**
- Modify: `utils/screener.py` (add `reset_models()` function after `models_loaded()`)
- Modify: `tests/test_screener.py` (add `TestDefenseInDepthLayer3` class)
- Modify: `tests/conftest.py` (add autouse fixture)

- [ ] **Step 1: Write failing test for `reset_models()` function**

```python
class TestDefenseInDepthLayer3:
    """
    Layer 3: Environment guards for test isolation.
    
    Defense-in-depth: Prevents module state pollution between tests.
    """

    def test_reset_models_clears_global_state(self):
        """reset_models() should clear all cached state to defaults."""
        import utils.screener as screener

        # Pollute the state
        screener._classifier = "fake_classifier"
        screener._label_encoder = "fake_encoder"
        screener._st_model = "fake_st_model"
        screener._ST_MODEL_NAME = "polluted-model-name"

        # Reset should exist and clear state
        screener.reset_models()

        assert screener._classifier is None
        assert screener._label_encoder is None
        assert screener._st_model is None
        assert screener._ST_MODEL_NAME == "all-MiniLM-L6-v2"  # Default value
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_screener.py::TestDefenseInDepthLayer3::test_reset_models_clears_global_state -v
```

Expected: FAIL — `reset_models` function does not exist

- [ ] **Step 3: Implement `reset_models()` function in `utils/screener.py`**

Add after `models_loaded()` function (around line 75):

```python
def reset_models() -> None:
    """
    Reset all cached models and state to defaults.

    Use in test fixtures to ensure clean state between tests.
    This prevents module state pollution where one test's mocks
    leak into another test.
    """
    global _classifier, _label_encoder, _st_model, _ST_MODEL_NAME

    _classifier = None
    _label_encoder = None
    _st_model = None
    _ST_MODEL_NAME = "all-MiniLM-L6-v2"  # Reset to default

    log.debug("Models reset to initial state")
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_screener.py::TestDefenseInDepthLayer3::test_reset_models_clears_global_state -v
```

Expected: PASS

- [ ] **Step 5: Add autouse fixture to `tests/conftest.py`**

Add at the end of the file:

```python
# ─── Defense-in-Depth: Environment Guards ─────────────────────────────────────

@pytest.fixture(autouse=True)
def reset_screener_state():
    """
    Reset screener module state before and after each test.
    
    Layer 3 defense-in-depth: Prevents module state pollution where
    one test's mocks or modifications leak into subsequent tests.
    
    This fixture is autouse=True because:
    - The bug was caused by module state pollution between tests
    - The reset operation is extremely cheap (~microseconds)
    - ALL tests benefit from guaranteed clean state
    """
    import utils.screener as screener

    # Reset before test
    if hasattr(screener, 'reset_models'):
        screener.reset_models()

    yield

    # Reset after test (cleanup for next test)
    if hasattr(screener, 'reset_models'):
        screener.reset_models()
```

- [ ] **Step 6: Run all tests to verify no regressions**

```bash
pytest -v --tb=short
```

Expected: All tests pass (state isolation should not break any existing tests)

- [ ] **Step 7: Commit**

```bash
git add utils/screener.py tests/test_screener.py tests/conftest.py
git commit -m "feat: add Layer 3 environment guard with reset_models() and autouse fixture"
```

---

## Task 4: Add Cross-Reference Comment to `test_integration.py`

**Files:**
- Modify: `tests/test_integration.py` (add clarifying comment to `TestRegressionGuards`)

- [ ] **Step 1: Add cross-reference docstring to `TestRegressionGuards`**

Update the class docstring in `tests/test_integration.py` around line 1130:

```python
class TestRegressionGuards:
    """
    Regression tests for model artifact integrity.
    
    These tests verify the ACTUAL model files (classifier.pkl, label_encoder.pkl)
    have the required attributes and properties. They are integration tests that
    load real artifacts.
    
    See also: tests/test_screener.py::TestDefenseInDepthLayer* for unit tests
    that validate the VALIDATION LOGIC itself using mocks.
    
    Defense-in-depth coverage:
    - Layer 1-2 unit tests: test_screener.py (mocked, fast)
    - Layer 4 artifact tests: THIS FILE (real files, integration)
    """
```

- [ ] **Step 2: Run integration tests to verify no changes**

```bash
pytest tests/test_integration.py::TestRegressionGuards -v
```

Expected: All 4 regression tests pass unchanged

- [ ] **Step 3: Commit**

```bash
git add tests/test_integration.py
git commit -m "docs: add cross-reference between defense-in-depth test classes"
```

---

## Task 5: Final Verification

**Files:**
- None (verification only)

- [ ] **Step 1: Run full test suite**

```bash
pytest -v
```

Expected: All tests pass (315+ tests — original 312 + 3 new defense-in-depth tests)

- [ ] **Step 2: Verify defense-in-depth tests specifically**

```bash
pytest tests/test_screener.py -k "DefenseInDepth" -v
```

Expected: All 3 Layer tests pass

- [ ] **Step 3: Verify autouse fixture is working**

```bash
pytest tests/test_screener.py::TestDefenseInDepthLayer3 -v --setup-show
```

Expected: Shows `reset_screener_state` fixture being invoked

- [ ] **Step 4: Run quick sanity check on main functionality**

```bash
pytest tests/test_screener.py::TestPredictRole -v
pytest tests/test_screener.py::TestMatchScore -v
```

Expected: All existing unit tests still pass with the new validation

- [ ] **Step 5: Document completion**

Mark Task 5 of the original training-script-main-refactor plan as complete.

---

## Summary

| Layer | Location | What It Validates | Test Type |
|-------|----------|-------------------|-----------|
| Layer 1 | `_load_models()` | Classifier has `st_model_name_` attribute | Unit (mocked) |
| Layer 2 | `predict_role()` | Embedding dimensions match classifier | Unit (mocked) |
| Layer 3 | `conftest.py` fixture | Module state reset between tests | Unit (autouse) |
| Layer 4 | `TestRegressionGuards` | Real model artifacts are valid | Integration (existing) |
