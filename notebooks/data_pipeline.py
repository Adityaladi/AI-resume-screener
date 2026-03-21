"""
notebooks/data_pipeline.py
---------------------------
Production data pipeline for the AI Resume Screener.

What it does:
  1. Loads both resume datasets
  2. Normalises column names
  3. Maps category names to a unified taxonomy
  4. Merges similar categories (domain knowledge)
  5. Deduplicates by resume text
  6. Validates final dataset quality
  7. Saves data/resumes_final.csv

Run from project root:
    python notebooks/data_pipeline.py

Input:
    data/resumes.csv          — original Kaggle dataset (2484 resumes, 24 categories)
    data/resumes_new_clean.csv — new dataset (13389 resumes, 43 categories)

Output:
    data/resumes_final.csv    — merged, clean, ready for training
"""

import sys
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR    = PROJECT_ROOT / "data"
DATASET_1   = DATA_DIR / "resumes.csv"
DATASET_2   = DATA_DIR / "resumes_new_clean.csv"
OUTPUT_PATH = DATA_DIR / "resumes_final.csv"

# ─── Unified category taxonomy ────────────────────────────────────────────────
# Maps ALL category name variants from both datasets to a single unified name.
# This ensures consistent labels after merging.
CATEGORY_NORMALISATION = {
    # Dataset 1 names → unified
    "INFORMATION-TECHNOLOGY":  "TECHNOLOGY",
    "DIGITAL-MEDIA":           "TECHNOLOGY",
    "HR":                      "HUMAN-RESOURCES",
    "BUSINESS-DEVELOPMENT":    "BUSINESS",
    "CONSULTANT":              "BUSINESS",
    "PUBLIC-RELATIONS":        "BUSINESS",
    "BANKING":                 "FINANCE",
    "ACCOUNTANT":              "FINANCE",
    "FITNESS":                 "HEALTH-FITNESS",
    "APPAREL":                 "CREATIVE",
    "ARTS":                    "CREATIVE",
    "DESIGNER":                "CREATIVE",

    # Dataset 2 names → unified
    "INFORMATION TECHNOLOGY":  "TECHNOLOGY",
    "DIGITAL MEDIA":           "TECHNOLOGY",
    "DEVOPS":                  "TECHNOLOGY",
    "NETWORK SECURITY ENGINEER": "TECHNOLOGY",
    "DATABASE":                "TECHNOLOGY",
    "DOTNET DEVELOPER":        "TECHNOLOGY",
    "JAVA DEVELOPER":          "TECHNOLOGY",
    "PYTHON DEVELOPER":        "TECHNOLOGY",
    "REACT DEVELOPER":         "TECHNOLOGY",
    "SAP DEVELOPER":           "TECHNOLOGY",
    "SQL DEVELOPER":           "TECHNOLOGY",
    "ETL DEVELOPER":           "TECHNOLOGY",
    "WEB DESIGNING":           "TECHNOLOGY",
    "TESTING":                 "TECHNOLOGY",
    "BLOCKCHAIN":              "TECHNOLOGY",
    "HUMAN RESOURCES":         "HUMAN-RESOURCES",
    "MANAGEMENT":              "BUSINESS",
    "OPERATIONS MANAGER":      "BUSINESS",
    "BUSINESS ANALYST":        "BUSINESS",
    "PMO":                     "BUSINESS",
    "PUBLIC RELATIONS":        "BUSINESS",
    "BANKING":                 "FINANCE",
    "ACCOUNTANT":              "FINANCE",
    "HEALTH AND FITNESS":      "HEALTH-FITNESS",
    "FOOD AND BEVERAGES":      "CHEF",
    "APPAREL":                 "CREATIVE",
    "ARTS":                    "CREATIVE",
    "DESIGNING":               "CREATIVE",
    "ARCHITECTURE":            "ENGINEERING",
    "CIVIL ENGINEER":          "ENGINEERING",
    "ELECTRICAL ENGINEERING":  "ENGINEERING",
    "MECHANICAL ENGINEER":     "ENGINEERING",
    "BUILDING AND CONSTRUCTION": "CONSTRUCTION",
    "DATA SCIENCE":            "DATA-SCIENCE",
    "EDUCATION":               "TEACHER",

    # Keep these as-is (already clean)
    "FINANCE":        "FINANCE",
    "SALES":          "SALES",
    "HEALTHCARE":     "HEALTH-FITNESS",   # f1=0.37 merged (overlapping wellness vocab)
    "AUTOMOBILE":     "ENGINEERING",      # f1=0.54 merged (automotive = engineering)
    "BPO":            "BUSINESS",         # f1=0.53 merged (BPO is business operations)
    "AVIATION":       "AVIATION",
    "AGRICULTURE":    "AGRICULTURE",
    "ADVOCATE":       "ADVOCATE",
    "CHEF":           "CHEF",
    "ENGINEERING":    "ENGINEERING",
    "CONSTRUCTION":   "CONSTRUCTION",
    "TEACHER":        "TEACHER",
    "TECHNOLOGY":     "TECHNOLOGY",
    "BUSINESS":       "BUSINESS",
    "CREATIVE":       "CREATIVE",
    "HEALTH-FITNESS": "HEALTH-FITNESS",
    "HUMAN-RESOURCES": "HUMAN-RESOURCES",
    "DATA-SCIENCE":   "DATA-SCIENCE",
}


def detect_columns(df: pd.DataFrame, path: Path) -> tuple[str, str]:
    """
    Auto-detect text and category column names.
    Production pattern: never hardcode column names — inspect the file.
    """
    cols = df.columns.str.strip().tolist()
    log.info(f"  Detected columns: {cols}")

    # Known text column variants
    text_candidates     = ["resume_text", "Resume_str", "Resume", "Text", "text", "resume"]
    # Known category column variants
    category_candidates = ["category", "Category", "label", "Label", "job_title"]

    text_col     = next((c for c in text_candidates     if c in cols), None)
    category_col = next((c for c in category_candidates if c in cols), None)

    if not text_col:
        raise ValueError(
            f"Could not find resume text column in {path.name}.\n"
            f"Available columns: {cols}\n"
            f"Expected one of: {text_candidates}"
        )
    if not category_col:
        raise ValueError(
            f"Could not find category column in {path.name}.\n"
            f"Available columns: {cols}\n"
            f"Expected one of: {category_candidates}"
        )

    log.info(f"  Using text column: '{text_col}' | category column: '{category_col}'")
    return text_col, category_col


def load_dataset(path: Path, text_col: str, category_col: str, label: str) -> pd.DataFrame:
    """Load a dataset and normalise to (resume_text, category) columns."""
    log.info(f"📂 Loading {label} from: {path}")
    if not path.exists():
        raise FileNotFoundError(f"{label} not found at {path}")

    df = pd.read_csv(path)

    # Auto-detect columns — overrides whatever was passed in
    text_col, category_col = detect_columns(df, path)

    df = df[[text_col, category_col]].copy()
    df.columns = ["resume_text", "category"]
    df.dropna(inplace=True)
    df["resume_text"] = df["resume_text"].str.strip()
    df["category"]    = df["category"].str.strip().str.upper()
    df = df[df["resume_text"].str.len() > 50]
    log.info(f"  Loaded {len(df)} resumes, {df['category'].nunique()} categories.")
    return df


def normalise_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Map all category variants to unified taxonomy."""
    log.info("🗂️  Normalising category names...")
    before = df["category"].nunique()
    df = df.copy()
    df["category"] = df["category"].map(CATEGORY_NORMALISATION).fillna(df["category"])
    after = df["category"].nunique()
    log.info(f"  Categories: {before} → {after} after normalisation.")
    return df


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate resumes by text content."""
    log.info("🔍 Deduplicating by resume text...")
    before = len(df)
    df = df.drop_duplicates(subset=["resume_text"]).copy()
    after  = len(df)
    log.info(f"  Removed {before - after} duplicates. {after} resumes remaining.")
    return df


def validate(df: pd.DataFrame, min_samples: int = 50) -> pd.DataFrame:
    """
    Validate final dataset quality.
    Drop any categories still below min_samples after merging.
    """
    log.info(f"✅ Validating dataset (min {min_samples} samples per category)...")
    counts  = df["category"].value_counts()
    dropped = counts[counts < min_samples].index.tolist()

    if dropped:
        log.warning(f"  Dropping under-represented categories: {dropped}")
        df = df[~df["category"].isin(dropped)].copy()

    log.info(f"  Final: {len(df)} resumes, {df['category'].nunique()} categories.")
    log.info(f"\n  Category distribution:\n{df['category'].value_counts().to_string()}")
    return df


def main() -> None:
    print("\n" + "="*60)
    print("  AI Resume Screener — Data Pipeline")
    print("="*60 + "\n")

    # 1. Load both datasets
    df1 = load_dataset(DATASET_1, "Resume_str", "Category", "Dataset 1 (original)")
    df2 = load_dataset(DATASET_2, "Text",       "category", "Dataset 2 (new)")

    # 2. Combine
    log.info("🔗 Merging datasets...")
    df = pd.concat([df1, df2], ignore_index=True)
    log.info(f"  Combined: {len(df)} resumes total.")

    # 3. Normalise categories
    df = normalise_categories(df)

    # 4. Deduplicate
    df = deduplicate(df)

    # 5. Validate and drop under-represented categories
    df = validate(df, min_samples=50)

    # 6. Save
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    log.info(f"\n💾 Saved final dataset → {OUTPUT_PATH}")
    log.info(f"   {len(df)} resumes | {df['category'].nunique()} categories")

    print("\n" + "="*60)
    print("  ✅ Data pipeline complete!")
    print(f"  Ready for training: {OUTPUT_PATH}")
    print("  Next: python notebooks/model_training.py")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
