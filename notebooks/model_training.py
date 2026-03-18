"""
notebooks/model_training.py
----------------------------
Train and evaluate three classifiers on the Kaggle Resume Dataset.
Saves the best-performing model, TF-IDF vectorizer, and label encoder.

Run this script from the project root:
    python notebooks/model_training.py
"""

import os
import sys
import warnings
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

warnings.filterwarnings("ignore")

# Add project root to path so utils can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.preprocessor import clean_text

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH    = PROJECT_ROOT / "data" / "resumes.csv"
MODELS_DIR   = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CLASSIFIER_PATH   = MODELS_DIR / "classifier.pkl"
VECTORIZER_PATH   = MODELS_DIR / "vectorizer.pkl"
ENCODER_PATH      = MODELS_DIR / "label_encoder.pkl"


def load_data(path: Path) -> pd.DataFrame:
    """Load the resumes CSV and validate required columns."""
    print(f"[training] Loading dataset from: {path}")
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Download from: https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset\n"
            "Save as: data/resumes.csv"
        )
    df = pd.read_csv(path)

    # Support all known column name variants from different Kaggle versions
    if "Resume_str" in df.columns and "Category" in df.columns:
        # Kaggle dataset: gauravduttakiit/resume-dataset (has ID, Resume_str, Resume_html, Category)
        df = df[["Resume_str", "Category"]].copy()
        df.columns = ["resume_text", "category"]
    elif "Resume" in df.columns and "Category" in df.columns:
        df = df[["Resume", "Category"]].copy()
        df.columns = ["resume_text", "category"]
    elif "resume_text" in df.columns and "category" in df.columns:
        df = df[["resume_text", "category"]].copy()
    else:
        raise ValueError(
            f"CSV must have columns 'Resume_str'+'Category', 'Resume'+'Category', or "
            f"'resume_text'+'category'. Found: {list(df.columns)}"
        )

    df.dropna(inplace=True)
    print(f"[training] Loaded {len(df)} resumes across {df['category'].nunique()} categories.")
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Apply text cleaning to all resumes."""
    print("[training] Cleaning resume text (this may take a minute)...")
    df = df.copy()
    df["cleaned"] = df["resume_text"].apply(clean_text)
    df = df[df["cleaned"].str.strip().str.len() > 0]  # drop empties
    print(f"[training] Cleaning complete. {len(df)} usable resumes.")
    return df


def vectorize(X_train: list, X_test: list) -> tuple:
    """Fit TF-IDF on training data and transform both splits."""
    print("[training] Fitting TF-IDF vectorizer (max_features=5000, bigrams)...")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),   # unigrams + bigrams (captures 'machine learning', 'deep learning')
        sublinear_tf=True,    # apply log(1+tf) to reduce frequency dominance
        min_df=2,             # ignore terms appearing in fewer than 2 docs (noise)
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)
    return X_train_vec, X_test_vec, vectorizer


def evaluate_model(name: str, model, X_test, y_test) -> float:
    """Print classification report and return accuracy."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n{'='*60}")
    print(f"  Model: {name}")
    print(f"  Accuracy: {acc*100:.2f}%")
    print("-" * 60)
    print(classification_report(y_test, y_pred))
    return acc


def train_all(X_train, X_test, y_train, y_test) -> tuple:
    """
    Train MultinomialNB, KNN, and SVC. Return the best model and its name.
    """
    models = {
        "MultinomialNB": MultinomialNB(alpha=0.1),
        "KNeighborsClassifier": KNeighborsClassifier(n_neighbors=5, metric="cosine"),
        # C=10: tighter margin → better separation across 25 distinct job categories
        "SVC": SVC(kernel="linear", C=10, probability=True, random_state=42),
    }

    results: dict[str, tuple] = {}

    for name, model in models.items():
        print(f"\n[training] Training {name}...")
        model.fit(X_train, y_train)
        acc = evaluate_model(name, model, X_test, y_test)
        results[name] = (model, acc)

    best_name, (best_model, best_acc) = max(results.items(), key=lambda x: x[1][1])
    print(f"\n{'='*60}")
    print(f"  [BEST] Best model: {best_name} ({best_acc*100:.2f}%)")
    print(f"{'='*60}\n")

    return best_model, best_name, best_acc


def save_artifacts(model, vectorizer, encoder) -> None:
    """Persist the model, vectorizer, and label encoder to disk."""
    joblib.dump(model,      CLASSIFIER_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(encoder,    ENCODER_PATH)
    print(f"[training] Saved classifier  → {CLASSIFIER_PATH}")
    print(f"[training] Saved vectorizer  → {VECTORIZER_PATH}")
    print(f"[training] Saved encoder     → {ENCODER_PATH}")


def main() -> None:
    """Full training pipeline: load → preprocess → split → train → save."""
    # 1. Load data
    df = load_data(DATA_PATH)

    # 2. Clean text
    df = preprocess(df)

    # 3. Encode labels
    encoder = LabelEncoder()
    df["label"] = encoder.fit_transform(df["category"])
    print(f"[training] Categories: {list(encoder.classes_)}")

    # 4. Train/test split (80/20, stratified)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["cleaned"].tolist(),
        df["label"].tolist(),
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    # 5. Vectorize
    X_train_vec, X_test_vec, vectorizer = vectorize(X_train_raw, X_test_raw)

    # 6. Train all models, pick best
    best_model, best_name, best_acc = train_all(
        X_train_vec, X_test_vec, y_train, y_test
    )

    # 7. Warn if accuracy target not met
    if best_acc < 0.85:
        print(f"[WARNING] Best accuracy {best_acc*100:.2f}% is below the 85% target.")
        print("          Try: tuning SVC C parameter, adding more data, or feature engineering.")
    else:
        print(f"[SUCCESS] Target accuracy of 85%+ achieved with {best_name}!")

    # 8. Save artifacts
    save_artifacts(best_model, vectorizer, encoder)
    print("\n[training] Done! Models are ready for use by app/app.py.")


if __name__ == "__main__":
    main()
