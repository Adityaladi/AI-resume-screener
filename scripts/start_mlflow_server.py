#!/usr/bin/env python
"""
scripts/start_mlflow_server.py
-------------------------------
Start a local MLflow tracking server.

Usage:
    python scripts/start_mlflow_server.py

This starts an MLflow UI at http://localhost:5001 with:
- Backend store: ./mlruns (SQLite)
- Artifact store: ./mlruns (file system)

For production, consider:
- PostgreSQL backend store
- S3/Azure Blob artifact store
- Reverse proxy with authentication
"""

import os
import sys
import subprocess
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.mlflow_utils import MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME


def start_mlflow_server(
    host: str = "127.0.0.1",
    port: int = 5001,
    backend_store: str = "./mlruns",
    artifact_root: str = "./mlruns",
):
    """
    Start MLflow tracking server.

    Args:
        host: Host to bind server to
        port: Port to run server on
        backend_store: Path to backend store (SQLite DB)
        artifact_root: Path to artifact storage
    """
    print("=" * 70)
    print("Starting MLflow Tracking Server")
    print("=" * 70)
    print(f"  Host:           {host}")
    print(f"  Port:           {port}")
    print(f"  Backend Store:  {backend_store}")
    print(f"  Artifact Root:  {artifact_root}")
    print(f"  UI URL:         http://{host}:{port}")
    print("=" * 70)
    print()
    print("Configuration from .env:")
    print(f"  MLFLOW_TRACKING_URI:     {MLFLOW_TRACKING_URI}")
    print(f"  MLFLOW_EXPERIMENT_NAME:  {MLFLOW_EXPERIMENT_NAME}")
    print("=" * 70)
    print()

    # Create directories if they don't exist
    Path(backend_store).mkdir(parents=True, exist_ok=True)
    Path(artifact_root).mkdir(parents=True, exist_ok=True)

    print("Starting server... (Press Ctrl+C to stop)")
    print()

    try:
        subprocess.run(
            [
                "mlflow",
                "server",
                "--host",
                host,
                "--port",
                str(port),
                "--backend-store-uri",
                f"sqlite:///{backend_store}/mlflow.db",
                "--default-artifact-root",
                artifact_root,
            ],
            check=True,
        )
    except KeyboardInterrupt:
        print("\n\nMLflow server stopped.")
    except subprocess.CalledProcessError as e:
        print(f"\nError starting MLflow server: {e}")
        sys.exit(1)
    except FileNotFoundError:
        print("\nERROR: MLflow not found. Install it with:")
        print("  pip install mlflow")
        sys.exit(1)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Start MLflow tracking server")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    parser.add_argument("--port", type=int, default=5001, help="Port to run on")
    parser.add_argument("--backend", default="./mlruns", help="Backend store path")
    parser.add_argument("--artifacts", default="./mlruns", help="Artifact root path")

    args = parser.parse_args()

    start_mlflow_server(
        host=args.host,
        port=args.port,
        backend_store=args.backend,
        artifact_root=args.artifacts,
    )
