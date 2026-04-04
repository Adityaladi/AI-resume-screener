# Test Failure Fix Design

## Context

Full test run failed due to missing application security module, missing model artifacts, and an `app.app` import resolution error in tests. The work must restore expected modules/artifacts and re-run verification in the worktree `C:\Projects\AI Resume screener\.worktrees\training-script-main-refactor`.

## Problem Statement

Current failures are caused by three root issues:

1) `ModuleNotFoundError: No module named 'app.security'` for most API/security tests.
2) Missing model artifacts in `models/` (`classifier.pkl`, `label_encoder.pkl`) causing `tests/test_screener.py` failures.
3) `AttributeError: module 'app' has no attribute 'app'` for tests patching `app.app.extract_text`, indicating incorrect module resolution for the `app` package.

## Goals

- Restore `app/security.py` so security and API tests can import it.
- Generate model artifacts in `models/` so screener tests can run without `RuntimeError`. Artifacts are runtime outputs only (not code changes).
- Ensure `app.app` resolves to the local module so test patching works.
- Re-run full `pytest -v` and report results.

## Non-Goals

- Redesign security or ML behavior.
- Change API endpoints or payloads.
- Commit changes unless explicitly requested.

## Proposed Approach

### Step 1: Restore `app/security.py`

- RED: run a single failing test to confirm the error:
  - `pytest tests/test_security.py::TestConfiguration::test_get_bool_env_true_values -v`
  - Expected: `ModuleNotFoundError: No module named 'app.security'`
- Recover `app/security.py` from the last known commit before deletion (`3561547^`). If unavailable, locate the last version in git history or from the main branch and verify the file contents match.
- GREEN: re-run targeted tests to verify imports:
  - `pytest tests/test_security.py::TestConfiguration::test_get_bool_env_true_values -v`
  - `pytest tests/test_app.py::TestHealthEndpoint::test_health_returns_200 -v`

### Step 2: Generate model artifacts

- RED: re-run a failing screener test to confirm the missing model artifacts error:
  - `pytest tests/test_screener.py::TestPredictRole::test_predict_role_empty_input_raises -v`
  - Expected: `RuntimeError: Model files not found`
- Run `python notebooks/model_training.py` in the worktree to generate (allowed per project rules):
  - `models/classifier.pkl`
  - `models/label_encoder.pkl`
- Verify artifacts exist and are loadable (e.g., `python -c "import joblib; joblib.load('models/classifier.pkl')"`).
- Re-run the failing screener tests to confirm model availability:
  - `pytest tests/test_screener.py::TestPredictRole::test_predict_role_empty_input_raises -v`
  - `pytest tests/test_screener.py::TestMatchScore::test_match_score_empty_resume_raises -v`

### Step 3: Fix `app.app` import resolution

- RED: reproduce failing test (primary) and capture evidence of import resolution:
  - `python -c "import app; print(app.__file__)"`
  - `python -c "import app.app; print(app.app.__file__)"` (expected to fail before fix)
  - `pytest tests/test_app.py::TestHelperFunctions::test_process_single_resume_success -v`
- Fix only if the module resolves outside the repo or fails to resolve:
  - Prefer adding an explicit `sys.path` insertion in `tests/conftest.py` before any patching.
  - Only adjust `app/__init__.py` if package discovery is still broken.
- GREEN: re-run a focused app test that patches `app.app`:
  - `pytest tests/test_app.py::TestHelperFunctions::test_process_single_resume_success -v`

### Step 4: Full verification

- Run `pytest -v` to confirm all tests pass (or report remaining failures).

## Files and Artifacts

- Restore: `app/security.py`
- Potential edit: `tests/conftest.py` (import path fix, only if needed)
- Potential edit: `app/__init__.py` (only if needed for package discovery)
- Generate artifacts: `models/classifier.pkl`, `models/label_encoder.pkl`

## Verification Plan

- Targeted tests after each step (as listed above) with recorded output and PASS/FAIL verdicts.
- Final full suite run:
  - `pytest -v`

## Risks and Mitigations

- Training may be slow or resource-heavy: run only once, confirm artifacts exist before re-running tests.
- Import resolution issues may be environment-specific: fix by explicitly controlling `sys.path` in tests rather than changing runtime behavior.
- Avoid broad refactors; limit changes to restoring expected modules and ensuring paths.
