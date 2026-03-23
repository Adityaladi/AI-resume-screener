#!/usr/bin/env python3
"""
scripts/check_drift.py
----------------------
CLI tool to check for model drift using PSI (Population Stability Index).

Usage:
    python scripts/check_drift.py --baseline models/baseline.json --predictions predictions.json
    python scripts/check_drift.py --baseline models/baseline.json --predictions predictions.json --json

Exit codes:
    0 = green  (PSI < 0.1, no significant drift)
    1 = yellow (0.1 <= PSI < 0.2, moderate drift)
    2 = red    (PSI >= 0.2, significant drift)
"""

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.monitoring import (
    load_baseline,
    compute_prediction_distribution,
    detect_drift,
    generate_drift_report,
)
from config.categories import VALID_CATEGORIES


def load_predictions(path: Path) -> list:
    """Load predictions from JSON file."""
    with open(path, "r") as f:
        data = json.load(f)

    # Support both {"predictions": [...]} and plain [...]
    if isinstance(data, list):
        return data
    elif isinstance(data, dict) and "predictions" in data:
        return data["predictions"]
    else:
        raise ValueError(
            f"Invalid predictions format. Expected list or {{'predictions': [...]}}"
        )


def main():
    """Run drift check."""
    parser = argparse.ArgumentParser(
        description="Check for model drift using PSI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exit codes:
  0 = green  (no significant drift)
  1 = yellow (moderate drift - investigate)
  2 = red    (significant drift - retrain)

Examples:
  %(prog)s --baseline models/baseline.json --predictions recent_predictions.json
  %(prog)s --baseline baseline.json --predictions preds.json --json
        """,
    )

    parser.add_argument(
        "--baseline",
        required=True,
        help="Path to baseline distribution JSON file",
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help="Path to predictions JSON file",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Custom category list (default: use built-in categories)",
    )
    parser.add_argument(
        "--yellow-threshold",
        type=float,
        default=0.1,
        help="PSI threshold for yellow/warning status (default: 0.1)",
    )
    parser.add_argument(
        "--red-threshold",
        type=float,
        default=0.2,
        help="PSI threshold for red/critical status (default: 0.2)",
    )

    args = parser.parse_args()

    # Validate paths
    baseline_path = Path(args.baseline)
    predictions_path = Path(args.predictions)

    if not baseline_path.exists():
        print(f"Error: Baseline file not found: {baseline_path}", file=sys.stderr)
        sys.exit(3)

    if not predictions_path.exists():
        print(f"Error: Predictions file not found: {predictions_path}", file=sys.stderr)
        sys.exit(3)

    # Load baseline
    baseline_data = load_baseline(baseline_path)
    if baseline_data is None:
        print(f"Error: Could not load baseline from {baseline_path}", file=sys.stderr)
        sys.exit(3)

    baseline_dist = baseline_data["distribution"]

    # Load predictions
    try:
        predictions = load_predictions(predictions_path)
    except Exception as e:
        print(f"Error loading predictions: {e}", file=sys.stderr)
        sys.exit(3)

    # Use categories from args, baseline metadata, or default
    categories = args.categories
    if categories is None:
        metadata = baseline_data.get("metadata", {})
        categories = metadata.get("categories", VALID_CATEGORIES)

    # Compute current distribution
    current_dist = compute_prediction_distribution(predictions, categories)

    # Generate drift report
    report = generate_drift_report(
        baseline_dist,
        current_dist,
        yellow_threshold=args.yellow_threshold,
        red_threshold=args.red_threshold,
        categories=categories,
    )
    report["n_predictions"] = len(predictions)
    report["baseline_file"] = str(baseline_path)
    report["predictions_file"] = str(predictions_path)

    # Output results
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = report["status"].upper()
        psi = report["psi"]
        message = report["message"]
        n_preds = report["n_predictions"]

        status_colors = {"GREEN": "OK", "YELLOW": "WARNING", "RED": "CRITICAL"}
        status_label = status_colors.get(status, status)

        print(f"Drift Status: [{status_label}] {status}")
        print(f"PSI Value:    {psi:.4f}")
        print(f"Predictions:  {n_preds}")
        print(f"Message:      {message}")

    # Exit with status code
    exit_codes = {"green": 0, "yellow": 1, "red": 2}
    sys.exit(exit_codes.get(report["status"], 3))


if __name__ == "__main__":
    main()
