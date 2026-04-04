# Test Failure Fix Design Spec

**Date:** 2026-04-04  
**Status:** Approved  
**Related Plan:** `docs/superpowers/plans/2026-03-23-training-script-main-refactor.md`

## Problem Statement

Task 5 (full verification) of the training script refactor plan is blocked by test failures. Running `pytest -v` produces ~100+ ERRORs and ~7 FAILs due to three root causes:

1. **Missing `app/security.py` module** — deleted in commit `3561547`
2. **Missing model artifacts** — `models/classifier.pkl` and `models/label_encoder.pkl` not present
3. **`app.app` import resolution** — test patches may fail if import path is incorrect

## Root Cause Analysis

### 1. Missing Security Module

Commit `3561547` ("Harden import-safety tests for training scripts") deleted `app/security.py`. This breaks:
- `tests/test_security.py`
- `tests/test_app.py`
- `tests/test_app_monitoring_endpoint.py`
- `tests/test_app_security_integration.py`
- `tests/conftest.py:257` (imports `app.security`)

The module is ~708 lines containing:
- API key authentication
- Rate limiting (per IP and per API key)
- Input validation
- Request logging / audit trail
- Security headers
- Flask middleware

### 2. Missing Model Artifacts

The `models/` directory does not contain the required pickle files:
- `models/classifier.pkl`
- `models/label_encoder.pkl`

These are needed by `tests/test_screener.py` for screening functionality tests.

### 3. Import Resolution

Some tests patch `app.app` which may fail if the Flask app is not properly importable after the security module is restored.

## Solution Design

### Task 1: Restore app/security.py

**Approach:** Recover from git history using `git show 3561547^:app/security.py`

**Verification:**
- File exists at `app/security.py`
- Import succeeds: `python -c "from app import security"`
- Security-related tests pass

### Task 2: Generate Model Artifacts

**Approach:** Run the training script to generate model files

**Command:** `python notebooks/model_training.py`

**Verification:**
- `models/classifier.pkl` exists
- `models/label_encoder.pkl` exists
- `tests/test_screener.py` passes

### Task 3: Fix Import Resolution (if needed)

**Approach:** Only execute if tests still fail after Tasks 1-2

**Potential fixes:**
- Ensure `app/__init__.py` exports required symbols
- Fix test patch targets to match actual import paths

### Task 4: Full Verification

**Command:** `pytest -v`

**Success criteria:** All tests pass (exit code 0)

## Execution Order

1. RED: Run `pytest tests/test_security.py -v` to confirm failure
2. Restore `app/security.py` from git history
3. GREEN: Run `pytest tests/test_security.py -v` to confirm pass
4. RED: Run `pytest tests/test_screener.py -v` to confirm failure
5. Generate model artifacts
6. GREEN: Run `pytest tests/test_screener.py -v` to confirm pass
7. Run full `pytest -v` and report results

## Non-Goals

- Modifying the security module implementation
- Retraining models with different parameters
- Refactoring test files

## Risks

- **Model training time:** Training may take several minutes
- **Model compatibility:** If training data changed, models may behave differently
- **Security module conflicts:** If other changes conflict with the restored module

## Rollback Plan

If restoration causes new issues:
1. Delete `app/security.py`
2. Investigate conflicts
3. Manually merge required changes
