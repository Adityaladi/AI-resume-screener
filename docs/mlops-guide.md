# MLOps Guide for AI Resume Screener

Production-ready MLOps features for the AI Resume Screener project.

## Table of Contents

1. [Security](#security)
2. [MLflow Experiment Tracking](#mlflow-experiment-tracking)
3. [Drift Monitoring](#drift-monitoring)
4. [Configuration](#configuration)

---

## Security

The API includes production security features via `app/security.py`.

### API Key Authentication

Protected endpoints (`/predict`, `/match`, `/batch`) require API key authentication.

```bash
# Set API keys via environment variable
export API_KEY_REQUIRED=true
export API_KEYS=key1,key2,key3

# Make authenticated request
curl -X POST http://localhost:5000/predict \
  -H "X-API-Key: key1" \
  -H "Content-Type: application/json" \
  -d '{"resume_text": "Python developer with 5 years experience"}'
```

### Rate Limiting

Prevents abuse with configurable rate limits.

```bash
# Configure rate limiting
export RATE_LIMIT_ENABLED=true
export RATE_LIMIT_REQUESTS=100  # requests per window
export RATE_LIMIT_WINDOW=60     # window in seconds
```

Response headers include rate limit info:
- `X-RateLimit-Limit`: Maximum requests allowed
- `X-RateLimit-Remaining`: Requests remaining
- `X-RateLimit-Reset`: Unix timestamp when window resets

### Security Headers

All responses include security headers:
- `X-Frame-Options: DENY`
- `X-Content-Type-Options: nosniff`
- `X-XSS-Protection: 1; mode=block`

---

## MLflow Experiment Tracking

MLflow integration for experiment tracking and model versioning via `utils/mlflow_utils.py`.

### Setup

```bash
# Configure MLflow
export MLFLOW_TRACKING_URI=http://localhost:5000
export MLFLOW_EXPERIMENT_NAME=resume-screener

# Start MLflow UI
mlflow ui --port 5000
```

### Usage in Training

```python
from utils.mlflow_utils import setup_experiment, run_context, log_model_metrics

# Setup experiment
experiment_id = setup_experiment("resume-classifier")

# Run training with automatic logging
with run_context("training-run", experiment_id) as run_id:
    # Training code here
    log_model_metrics(
        accuracy=0.95,
        f1_score=0.93,
        precision=0.94,
        recall=0.92
    )
```

### Available Functions

- `setup_experiment(name)`: Create or get experiment
- `log_model_params(params_dict)`: Log hyperparameters
- `log_model_metrics(metrics_dict)`: Log evaluation metrics
- `log_artifact_safely(path)`: Log model artifacts
- `run_context(name, experiment_id)`: Context manager for runs

---

## Drift Monitoring

PSI-based drift detection via `app/monitoring.py`.

### Drift Status Levels

| Status | PSI Range | Action |
|--------|-----------|--------|
| Green  | < 0.1     | Continue monitoring |
| Yellow | 0.1 - 0.2 | Investigate patterns |
| Red    | > 0.2     | Retrain model |

### API Endpoint

```bash
# Check drift status
curl http://localhost:5000/monitoring/drift
```

Response:
```json
{
  "status": "green",
  "psi": 0.05,
  "message": "No significant drift",
  "recommendation": "Continue monitoring. Model performance is stable.",
  "n_predictions": 1000,
  "timestamp": "2026-03-23T12:00:00+00:00"
}
```

### CLI Tool

```bash
# Check drift from command line
python scripts/check_drift.py \
  --baseline models/baseline.json \
  --predictions recent_predictions.json

# JSON output for CI/CD integration
python scripts/check_drift.py \
  --baseline models/baseline.json \
  --predictions predictions.json \
  --json
```

Exit codes:
- `0`: Green (no drift)
- `1`: Yellow (moderate drift)
- `2`: Red (significant drift)
- `3`: Error

### Creating a Baseline

```python
from app.monitoring import DriftMonitor, save_baseline
from config.categories import VALID_CATEGORIES

# After training, save prediction distribution as baseline
monitor = DriftMonitor(categories=VALID_CATEGORIES)
monitor.record_predictions(training_predictions)
monitor.save_current_as_baseline(
    "models/baseline.json",
    metadata={"model_version": "1.0.0"}
)
```

---

## Configuration

### Environment Variables

```bash
# Security
API_KEY_REQUIRED=true
API_KEYS=key1,key2,key3
RATE_LIMIT_ENABLED=true
RATE_LIMIT_REQUESTS=100
RATE_LIMIT_WINDOW=60

# MLflow
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=resume-screener

# Drift Monitoring
DRIFT_BASELINE_PATH=models/baseline.json

# Server
PORT=5000
FLASK_DEBUG=false
```

### .env.example

See `.env.example` for a complete template of all configuration options.

---

## CI/CD Integration

### Drift Check in Pipeline

```yaml
# GitHub Actions example
- name: Check Model Drift
  run: |
    python scripts/check_drift.py \
      --baseline models/baseline.json \
      --predictions predictions.json \
      --json > drift_report.json
    
    # Fail pipeline if red drift
    exit_code=$?
    if [ $exit_code -eq 2 ]; then
      echo "Significant drift detected! Consider retraining."
      exit 1
    fi
```

### MLflow in Training Pipeline

```yaml
- name: Train Model with MLflow
  env:
    MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_URI }}
  run: |
    python notebooks/model_training.py
```
