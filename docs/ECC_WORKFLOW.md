# AI Resume Screener - ECC Workflow Guide

## Project Overview

**Type**: Python ML Application (scikit-learn, XGBoost, Flask, Streamlit)
**Goal**: Classify resumes, score job matches, identify skill gaps
**Stack**: Python 3.10+, TF-IDF, sentence-transformers, Flask, Streamlit

---

## ECC Workflow Commands

### 1. Feature Development Workflow

```bash
/plan "Add [feature]"          # Create implementation blueprint
/tdd                           # Enforce test-first workflow
/code-review                   # Quality check after implementation
/verify                        # Run verification loop
```

### 2. Model Training Workflow

```bash
/plan "Improve model accuracy above 85%"
# → planner analyzes current performance, suggests approaches
/multi-plan                    # For complex ML experiments
/verify                        # Validate model performance
```

### 3. Bug Fix Workflow

```bash
/plan "Fix [issue]"             # Diagnose root cause
# → planner identifies the issue
/tdd                           # Write failing test first
/code-review                   # Review the fix
```

---

## Project-Specific Commands

### Model Development

| Command | Purpose |
|---------|---------|
| `/plan "Add XGBoost classifier"` | Plan ML model addition |
| `/python-review` | PEP 8, type hints, security review |
| `/verify` | Run training script + validate metrics |

### API Development

| Command | Purpose |
|---------|---------|
| `/plan "Add new API endpoint"` | Plan Flask endpoint |
| `/tdd` | Write API tests first |
| `/code-review` | Check security (input validation, CORS) |

### UI Development

| Command | Purpose |
|---------|---------|
| `/plan "Add new Streamlit tab"` | Plan UI feature |
| `/e2e` | Generate Playwright E2E tests |

---

## Daily Workflow Template

### Morning: Start Working

```bash
/model sonnet                 # Use Sonnet for most tasks
/opencode                     # Start session
/checkpoint                   # Load previous state
```

### During Development

```bash
/plan "Add batch processing for ZIP uploads"
# → Planner creates implementation plan

/tdd                          # Start with tests
# → Write test in tests/test_batch.py
# → Implement in utils/screener.py
# → Verify with /verify

/code-review                  # Quality check
/test-coverage                # Ensure 80%+ coverage
```

### Before Commit

```bash
/python-review                 # Python-specific checks
/security                     # Scan for vulnerabilities
/verify                       # Final verification
```

### End of Session

```bash
/checkpoint                   # Save state
/compact                      # Compact context
```

---

## Agent Delegation Map

| Task | Use Agent | Command |
|------|----------|---------|
| Plan new feature | `planner` | `/plan "Add feature"` |
| Plan ML experiments | `planner` + `architect` | `/multi-plan` |
| Write tests | `tdd-guide` | `/tdd` |
| Review Python code | `python-reviewer` | `/python-review` |
| Fix build errors | `build-error-resolver` | `/build-fix` |
| Security audit | `security-reviewer` | `/security` |
| Dead code cleanup | `refactor-cleaner` | `/refactor-clean` |
| Documentation | `doc-updater` | `/update-docs` |

---

## Python Project Conventions

### Code Standards

```python
# utils/screener.py
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

@dataclass
class PredictionResult:
    """Result of resume classification."""
    role: str
    confidence: float
    keywords: list[str]

def predict_role(resume_text: str, model, vectorizer) -> PredictionResult:
    """
    Predict job role from resume text.
    
    Args:
        resume_text: Raw resume text
        model: Trained classifier
        vectorizer: Fitted TF-IDF vectorizer
    
    Returns:
        PredictionResult with predicted role and confidence
    """
    # Implementation...
```

### File Organization

```
project/
├── app/                      # Flask API + Streamlit
│   ├── app.py               # Flask endpoints
│   └── streamlit_app.py     # UI
├── utils/                   # Core logic
│   ├── screener.py         # Prediction logic
│   ├── preprocessor.py      # Text cleaning
│   └── parser.py           # PDF parsing
├── models/                  # Trained models (.pkl)
├── notebooks/               # Training scripts
├── tests/                   # Unit tests
│   ├── test_screener.py
│   ├── test_preprocessor.py
│   └── test_parser.py
└── data/                    # Dataset
```

---

## Testing Requirements

### Unit Tests (pytest)

```bash
pytest tests/ -v --cov=utils --cov-report=html
```

### Coverage Targets

| Component | Target |
|-----------|--------|
| utils/*.py | 80%+ |
| app/*.py | 70%+ |
| Overall | 75%+ |

### Test Structure

```python
# tests/test_screener.py
import pytest
from utils.screener import predict_role, match_score

class TestPredictRole:
    def test_returns_role_and_confidence(self):
        # Given
        resume_text = "Python developer with ML experience"
        
        # When
        result = predict_role(resume_text, model, vectorizer)
        
        # Then
        assert result.role is not None
        assert 0 <= result.confidence <= 1
    
    def test_handles_empty_text(self):
        with pytest.raises(ValueError):
            predict_role("", model, vectorizer)
```

---

## Model Training Workflow

### Experiment Tracking

```bash
/multi-plan "Optimize XGBoost hyperparameters"
# → Spawns planner + architect agents
# → Plans experiment strategy
```

### Verification Checklist

```bash
/verify
# → Runs: pytest + coverage + lint
```

### Quality Gates

```bash
/quality-gate utils/screener.py
# → Checks: type hints, docstrings, test coverage
```

---

## Key ECC Commands Reference

| Command | Category | Description |
|---------|----------|-------------|
| `/plan "task"` | Planning | Create implementation blueprint |
| `/tdd` | Development | Enforce test-first workflow |
| `/code-review` | Quality | Review code changes |
| `/python-review` | Python | PEP 8, type hints, security |
| `/build-fix` | Debug | Fix build/errors |
| `/verify` | Quality | Run verification loop |
| `/checkpoint` | Session | Save/load state |
| `/model-route` | Efficiency | Route by complexity |
| `/multi-plan` | Complex | Multi-agent planning |
| `/test-coverage` | Testing | Analyze coverage |
| `/security` | Security | Vulnerability scan |
| `/refactor-clean` | Maintenance | Remove dead code |
| `/e2e` | Testing | Playwright E2E tests |
| `/update-docs` | Docs | Sync documentation |

---

## Model Performance Targets

| Metric | Current | Target |
|--------|---------|--------|
| Classification Accuracy | 67% | 85%+ |
| F1 Score | 0.66 | 0.80+ |
| Test Coverage | - | 80%+ |

---

## Security Checklist

Before commits:
- [ ] No hardcoded API keys or secrets
- [ ] Input validation on all API endpoints
- [ ] File upload size limits
- [ ] PDF parsing errors handled gracefully
- [ ] Run `/security` scan

---

## Quick Start

```bash
# 1. Start session
opencode

# 2. Plan task
/plan "Improve classification accuracy"

# 3. Implement with TDD
/tdd

# 4. Review
/code-review
/python-review

# 5. Verify
/verify

# 6. Commit
git add -A
git commit -m "feat: improve model accuracy"
```
