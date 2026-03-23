# MLflow Quick Reference

## Start MLflow UI
```bash
# Local file system
mlflow ui --port 5001

# Custom tracking URI
mlflow ui --backend-store-uri file:./mlruns --port 5001
```

## Start MLflow Server
```bash
# Simple (file system backend)
python scripts/start_mlflow_server.py

# With custom settings
python scripts/start_mlflow_server.py --host 0.0.0.0 --port 5001

# Production (PostgreSQL + S3)
mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --backend-store-uri postgresql://user:pass@host/mlflow \
  --default-artifact-root s3://bucket/mlflow-artifacts
```

## Environment Variables
```bash
# Tracking URI
export MLFLOW_TRACKING_URI=http://localhost:5001

# Experiment name
export MLFLOW_EXPERIMENT_NAME=resume-screener

# AWS (for S3 artifacts)
export AWS_ACCESS_KEY_ID=your_key
export AWS_SECRET_ACCESS_KEY=your_secret

# Azure (for Blob artifacts)
export AZURE_STORAGE_CONNECTION_STRING="..."
```

## Python API

### Start a Run
```python
import mlflow

with mlflow.start_run():
    mlflow.log_param("alpha", 0.5)
    mlflow.log_metric("rmse", 0.82)
    mlflow.sklearn.log_model(model, "model")
```

### Search Runs
```python
from mlflow.tracking import MlflowClient

client = MlflowClient()
runs = client.search_runs(
    experiment_ids=["1"],
    filter_string="metrics.accuracy > 0.9",
    order_by=["metrics.accuracy DESC"]
)
```

### Load Model
```python
# By run ID
model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")

# From registry
model = mlflow.pyfunc.load_model("models:/resume-classifier/Production")
```

### Register Model
```python
mlflow.register_model(
    model_uri=f"runs:/{run_id}/model",
    name="resume-classifier"
)
```

## CLI Commands

```bash
# List experiments
mlflow experiments list

# Create experiment
mlflow experiments create --experiment-name my-experiment

# Search runs
mlflow runs list --experiment-id 1

# Delete run
mlflow runs delete --run-id abc123

# Serve model
mlflow models serve -m models:/resume-classifier/Production -p 5002
```

## Project Integration

### Train with MLflow
```bash
# Automatically logs to MLflow
python notebooks/model_training.py
```

### Check Drift
```bash
# Logs drift metrics to MLflow
python scripts/check_drift.py
```

### View UI
```bash
mlflow ui --port 5001
```
Open http://localhost:5001
