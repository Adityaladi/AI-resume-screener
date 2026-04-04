# Defense-in-Depth Validation Design Spec

**Date:** 2026-04-04  
**Status:** Approved  
**Related Plan:** `docs/superpowers/plans/2026-04-04-defense-in-depth-validation.md`  
**Prerequisite:** `docs/superpowers/specs/2026-04-04-test-failure-fix-design.md` (completed)

## Problem Statement

The test failures fixed in the prerequisite spec revealed structural weaknesses in `utils/screener.py`:

1. **Silent model incompatibility:** If a classifier lacks the `st_model_name_` attribute, the screener silently defaults to a 384-dim embedding model, causing feature dimension mismatches at prediction time.

2. **Late error detection:** Feature dimension errors only surface deep in sklearn's predict methods with cryptic messages like "X has 384 features, but LogisticRegression is expecting 768 features."

3. **Test state pollution:** Module-level globals (`_classifier`, `_st_model`, `_ST_MODEL_NAME`) can leak between tests, causing intermittent failures that are hard to diagnose.

These issues were symptoms of missing validation at multiple layers. Per the systematic-debugging skill's `defense-in-depth.md` pattern, validation should exist at **every layer data passes through** to make bugs structurally impossible.

## Root Cause Analysis

### Current Validation (Insufficient)

| Layer | What Exists | Gap |
|-------|-------------|-----|
| Layer 1: Entry Point | `_load_models()` validates files exist | Does NOT validate classifier has required metadata |
| Layer 2: Business Logic | `predict_role()` validates input is non-empty string | Does NOT validate embedding dimensions match classifier |
| Layer 3: Environment | None | No mechanism to reset module state between tests |
| Layer 4: Tests | Regression tests added | Already addressed in prerequisite spec |

### Why Single-Point Validation Failed

The original training script set `clf.st_model_name_ = "all-mpnet-base-v2"` correctly. But when a model was trained without this attribute (or with an old script), nothing caught the error until prediction time. The error message ("768 features expected, got 384") did not explain the root cause (wrong embedding model loaded due to missing attribute).

## Solution Design

Add validation at three layers following the defense-in-depth pattern:

### Layer 1: Entry Point Validation

**Location:** `_load_models()` in `utils/screener.py`

**Validation:**
```python
if not hasattr(_classifier, "st_model_name_"):
    raise RuntimeError(
        "Classifier missing 'st_model_name_' attribute. "
        "This attribute is required to ensure embedding dimension compatibility. "
        "Retrain the model with: clf.st_model_name_ = 'model-name'"
    )
```

**Purpose:** Fail fast at load time with a clear, actionable error message.

### Layer 2: Business Logic Validation

**Location:** `predict_role()` in `utils/screener.py`, after embedding generation

**Validation:**
```python
embedding_dim = embedding.shape[1]
expected_dim = getattr(_classifier, "n_features_in_", None)
if expected_dim is not None and embedding_dim != expected_dim:
    raise ValueError(
        f"Embedding dimension mismatch: got {embedding_dim}-dim embeddings "
        f"but classifier expects {expected_dim} features. "
        f"Current embedding model: {_ST_MODEL_NAME}. "
        f"Classifier was trained with: {getattr(_classifier, 'st_model_name_', 'unknown')}"
    )
```

**Purpose:** Catch mismatches even if Layer 1 was bypassed (e.g., via mocking in tests).

### Layer 3: Environment Guards

**Location:** `reset_models()` function in `utils/screener.py` + autouse fixture in `tests/conftest.py`

**Implementation:**
1. Add `reset_models()` function that clears all module-level globals to defaults
2. Add `@pytest.fixture(autouse=True)` that calls `reset_models()` before and after each test

**Purpose:** Prevent test pollution where one test's mocks leak into another.

## Success Criteria

1. Classifier without `st_model_name_` attribute raises `RuntimeError` at load time
2. Embedding dimension mismatch raises `ValueError` with clear diagnostic info
3. Module state is automatically reset between tests
4. All existing tests (312+) continue to pass
5. Three new defense-in-depth unit tests pass

## Test Strategy

| Layer | Test Type | Location |
|-------|-----------|----------|
| Layer 1 | Unit test with temp model file | `test_screener.py::TestDefenseInDepthLayer1` |
| Layer 2 | Unit test with mocked classifier | `test_screener.py::TestDefenseInDepthLayer2` |
| Layer 3 | Unit test for reset function | `test_screener.py::TestDefenseInDepthLayer3` |

## Non-Goals

- Modifying the training script (already has `st_model_name_` assignment)
- Adding validation to `match_score()` (lower risk, can be added later if needed)
- Adding Layer 4 tests (already exist in `TestRegressionGuards`)

## Risks

- **Autouse fixture overhead:** Minimal — `reset_models()` sets 4 variables, ~microseconds per test
- **Breaking existing mocks:** Some tests patch `_classifier` directly; the reset fixture must run AFTER test-specific fixtures that set up mocks. Pytest's autouse execution order (autouse runs before non-autouse) should handle this correctly.

## Rollback Plan

If validation causes unexpected failures:
1. Remove the autouse fixture from `conftest.py`
2. Remove validation checks from `_load_models()` and `predict_role()`
3. Keep `reset_models()` function for manual use
