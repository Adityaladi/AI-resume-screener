# MLflow Setup Guide

Complete guide to setting up and using MLflow tracking for the AI Resume Screener project.

## Quick Start (Local File System)

### 1. Install MLflow
```bash
pip install mlflow==2.13.0
```

### 2. Configure Environment
Copy `.env.example` to `.env` and configure:
```bash
MLFLOW_TRACKING_URI=file:./mlruns
MLFLOW_EXPERIMENT_NAME=resume-screener
MLFLOW_ENABLE_TRACKING=true
```

### 3. Train Models (Automatic Tracking)
```bash
python notebooks/model_training.py
```

MLflow will automatically log:
- Parameters (C, kernel, gamma, etc.)
- Metrics (accuracy, F1 scores per class)
- Artifacts (model files, confusion matrices)
- Model signature and requirements

### 4. View Results
```bash
mlflow ui --port 5001
```

Open http://localhost:5001 to view experiment results.

---

## MLflow Tracking Server (Recommended for Teams)

### Why Use a Tracking Server?

- **Centralized tracking** - Team shares experiment results
- **Remote access** - View results from anywhere
- **Better performance** - Dedicated server for logging
- **Scalability** - Handle multiple concurrent experiments

### Start Local Tracking Server

```bash
python scripts/start_mlflow_server.py
```

This starts a server at http://localhost:5001 with:
- Backend store: SQLite database in `./mlruns`
- Artifact store: Local file system in `./mlruns`

### Update Configuration

Update `.env`:
```bash
MLFLOW_TRACKING_URI=http://localhost:5001
```

Now all training runs will log to the centralized server.

---

## Production Setup Options

### Option 1: MLflow on AWS

#### Backend: RDS PostgreSQL
#### Artifacts: S3

```bash
# Set environment variables
export MLFLOW_TRACKING_URI=postgresql://user:pass@rds-host:5432/mlflow
export MLFLOW_S3_ENDPOINT_URL=https://s3.amazonaws.com

# Start server
mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --backend-store-uri $MLFLOW_TRACKING_URI \
  --default-artifact-root s3://your-bucket/mlflow-artifacts
```

#### Required AWS Configuration:
```bash
# ~/.aws/credentials
[default]
aws_access_key_id=YOUR_KEY
aws_secret_access_key=YOUR_SECRET
```

### Option 2: MLflow on Azure

#### Backend: Azure SQL Database
#### Artifacts: Azure Blob Storage

```bash
# Connection string format
export MLFLOW_TRACKING_URI="mssql+pyodbc://user:pass@server.database.windows.net:1433/mlflow?driver=ODBC+Driver+17+for+SQL+Server"

# Start server
mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --backend-store-uri $MLFLOW_TRACKING_URI \
  --default-artifact-root wasbs://container@account.blob.core.windows.net/mlflow
```

#### Required Azure Configuration:
```bash
export AZURE_STORAGE_CONNECTION_STRING="DefaultEndpointsProtocol=https;..."
```

### Option 3: Databricks Managed MLflow

Databricks provides managed MLflow with:
- Automatic infrastructure management
- Built-in authentication and access control
- Integration with Databricks notebooks

```python
# In .env
MLFLOW_TRACKING_URI=databricks
DATABRICKS_HOST=https://your-workspace.cloud.databricks.com
DATABRICKS_TOKEN=your-access-token
```

---

## Using MLflow in Your Code

### Manual Logging Example

```python
import mlflow
from utils.mlflow_utils import setup_experiment, log_metrics, register_model

# Start a run
experiment_id = setup_experiment("resume-screener", tags={"env": "production"})

with mlflow.start_run(experiment_id=experiment_id):
    # Log parameters
    mlflow.log_param("model_type", "LogisticRegression")
    mlflow.log_param("C", 1.0)
    
    # Train model
    model = train_model(X_train, y_train)
    
    # Log metrics
    mlflow.log_metric("accuracy", 0.92)
    mlflow.log_metric("f1_data_science", 0.89)
    
    # Log model
    mlflow.sklearn.log_model(model, "model")
    
    # Register model
    register_model("resume-classifier", run_id=mlflow.active_run().info.run_id)
```

### Automatic Logging (Enabled by Default)

The training script (`notebooks/model_training.py`) uses `mlflow.autolog()` which automatically logs:
- All scikit-learn model parameters
- Training metrics
- Model artifacts
- Preprocessing pipelines

---

## Viewing Experiment Results

### MLflow UI

```bash
mlflow ui --port 5001
```

Features:
- Compare runs side-by-side
- Visualize metrics over time
- Download artifacts (models, plots)
- Search and filter experiments

### Programmatic Access

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Get experiment
experiment = client.get_experiment_by_name("resume-screener")

# List runs
runs = client.search_runs(experiment_ids=[experiment.experiment_id])

# Get best run by metric
best_run = max(runs, key=lambda r: r.data.metrics.get("accuracy", 0))

print(f"Best accuracy: {best_run.data.metrics['accuracy']}")
print(f"Run ID: {best_run.info.run_id}")
```

---

## Model Registry

### Register a Model

```python
from utils.mlflow_utils import register_model

# After training
run_id = "abc123..."
register_model("resume-classifier", run_id=run_id, tags={"version": "v1.0"})
```

### Load Registered Model

```python
import mlflow

# Load latest version
model = mlflow.pyfunc.load_model("models:/resume-classifier/Production")

# Load specific version
model = mlflow.pyfunc.load_model("models:/resume-classifier/3")
```

### Transition Model Stages

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Transition to Production
client.transition_model_version_stage(
    name="resume-classifier",
    version=3,
    stage="Production"
)
```

---

## CI/CD Integration

### GitHub Actions Example

```yaml
name: Train and Log with MLflow

on:
  push:
    branches: [main]

jobs:
  train:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.12'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      
      - name: Train model
        env:
          MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}
        run: |
          python notebooks/model_training.py
      
      - name: Check drift
        run: |
          python scripts/check_drift.py
```

---

## Troubleshooting

### Issue: "Could not find or load MLflow"

**Solution:**
```bash
pip install mlflow==2.13.0
```

### Issue: "Permission denied writing to mlruns"

**Solution:**
```bash
# Create directory with correct permissions
mkdir -p mlruns
chmod 755 mlruns
```

### Issue: "Connection refused to tracking server"

**Solution:**
1. Check server is running: `ps aux | grep mlflow`
2. Verify port is not in use: `lsof -i :5001`
3. Check firewall allows port 5001

### Issue: "S3 artifacts not uploading"

**Solution:**
```bash
# Verify AWS credentials
aws s3 ls s3://your-bucket/

# Install boto3
pip install boto3

# Set correct permissions on S3 bucket
```

---

## Best Practices

1. **Tag runs meaningfully**
   ```python
   mlflow.set_tags({
       "model_type": "logistic_regression",
       "data_version": "v2.1",
       "engineer": "your_name"
   })
   ```

2. **Log dataset information**
   ```python
   mlflow.log_param("dataset_size", len(X_train))
   mlflow.log_param("num_features", X_train.shape[1])
   mlflow.log_param("class_balance", dict(y_train.value_counts()))
   ```

3. **Save important artifacts**
   ```python
   mlflow.log_artifact("confusion_matrix.png")
   mlflow.log_artifact("feature_importance.csv")
   ```

4. **Version your experiments**
   - Use clear experiment names: `resume-screener-v2`
   - Tag production runs: `{"stage": "production"}`

5. **Clean up old runs periodically**
   ```python
   # Delete runs older than 90 days
   from datetime import datetime, timedelta
   
   cutoff = datetime.now() - timedelta(days=90)
   old_runs = client.search_runs(
       experiment_ids=[exp_id],
       filter_string=f"attributes.start_time < {int(cutoff.timestamp() * 1000)}"
   )
   
   for run in old_runs:
       client.delete_run(run.info.run_id)
   ```

---

## Resources

- **MLflow Documentation**: https://mlflow.org/docs/latest/
- **MLflow Tracking**: https://mlflow.org/docs/latest/tracking.html
- **Model Registry**: https://mlflow.org/docs/latest/model-registry.html
- **Deployment**: https://mlflow.org/docs/latest/models.html#deployment

---

## Support

For issues specific to this project:
- GitHub: https://github.com/Adityaladi/AI-resume-screener
- Create an issue with `[MLflow]` prefix
