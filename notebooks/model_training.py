"""
notebooks/model_training.py
----------------------------
Production-grade training pipeline for the AI Resume Screener.

Architecture:
    resumes_final.csv
        ↓
    clean_text() — normalise resume text
        ↓
    all-mpnet-base-v2 — 768-dim semantic embeddings (accuracy-optimised)
        ↓
    LogisticRegression + SVC(RBF) — best classifiers for dense vectors
        ↓
    Best model saved to models/

Run from project root:
    python notebooks/model_training.py

Prerequisites:
    python notebooks/data_pipeline.py   ← run this first
"""

import sys
import logging
import warnings
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from contextlib import nullcontext

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sentence_transformers import SentenceTransformer
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns
import json

warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.preprocessor import clean_text

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH        = PROJECT_ROOT / "data" / "resumes_final.csv"
MODELS_DIR       = PROJECT_ROOT / "models"
CACHE_DIR        = PROJECT_ROOT / "models" / "cache"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CLASSIFIER_PATH  = MODELS_DIR / "classifier.pkl"
ENCODER_PATH     = MODELS_DIR / "label_encoder.pkl"
EMBEDDINGS_CACHE = CACHE_DIR  / "embeddings_mpnet.npz"

# ─── Config ───────────────────────────────────────────────────────────────────
ST_MODEL_NAME   = "all-mpnet-base-v2"   # 768-dim accuracy-optimised model
MIN_SAMPLES     = 50
TARGET_ACCURACY = 0.85
TEST_SIZE       = 0.2
RANDOM_STATE    = 42

# ─── MLflow ───────────────────────────────────────────────────────────────────
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
    log.info("✅ MLflow detected.")
    log.info("   Run 'mlflow ui' to view at http://127.0.0.1:5000")
except ImportError:
    MLFLOW_AVAILABLE = False
    log.warning("MLflow not installed — skipping tracking.")


# ─── Step 1: Load ─────────────────────────────────────────────────────────────
def load_data(path: Path) -> pd.DataFrame:
    log.info(f"📂 Loading dataset: {path}")
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Run: python notebooks/data_pipeline.py first."
        )
    df = pd.read_csv(path)
    df.dropna(inplace=True)
    log.info(f"Loaded {len(df)} resumes, {df['category'].nunique()} categories.")
    return df


# ─── Step 2: Clean ────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    log.info("🧹 Cleaning resume text...")
    df = df.copy()
    df["cleaned"] = df["resume_text"].apply(clean_text)
    df = df[df["cleaned"].str.strip().str.len() > 0]
    log.info(f"Done. {len(df)} usable resumes.")
    return df


# ─── Step 3: Filter low-sample categories ────────────────────────────────────
def filter_categories(df: pd.DataFrame, min_samples: int) -> pd.DataFrame:
    log.info(f"🔍 Filtering categories < {min_samples} samples...")
    counts  = df["category"].value_counts()
    dropped = counts[counts < min_samples].index.tolist()
    if dropped:
        log.warning(f"Dropping: {dropped}")
        df = df[~df["category"].isin(dropped)].copy()
    log.info(f"Remaining: {len(df)} resumes, {df['category'].nunique()} categories.")
    return df


# ─── Step 4: Embeddings ───────────────────────────────────────────────────────
def get_embeddings(texts: list, model_name: str, cache_path: Path) -> np.ndarray:
    """
    Encode texts with sentence-transformers.
    Caches to disk — first run ~10 min, subsequent runs instant.
    """
    if cache_path.exists():
        log.info(f"📦 Loading cached embeddings: {cache_path}")
        cached = np.load(cache_path, allow_pickle=True)
        if int(cached["n_texts"]) == len(texts):
            log.info(f"Cache hit! Shape: {cached['embeddings'].shape}")
            return cached["embeddings"]
        log.info("Cache mismatch — re-encoding...")

    log.info(f"🤖 Encoding {len(texts)} resumes with {model_name}...")
    log.info("   First run: ~10 min on CPU. Grab a coffee ☕")

    st_model   = SentenceTransformer(model_name)
    embeddings = st_model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    np.savez(cache_path, embeddings=embeddings, n_texts=len(texts))
    log.info(f"💾 Cached → {cache_path} | Shape: {embeddings.shape}")
    return embeddings


# ─── Step 5: Train ────────────────────────────────────────────────────────────
def cross_validate_model(model, X: np.ndarray, y: list, name: str) -> dict:
    """
    Enhanced cross-validation tracking accuracy, macro-F1, weighted-F1, precision, recall.
    Returns dict with mean scores for all metrics.
    """
    log.info(f"🔄 5-fold CV: {name}...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    
    # Track multiple metrics
    scoring = {
        'accuracy': 'accuracy',
        'precision_macro': 'precision_macro',
        'recall_macro': 'recall_macro',
        'f1_macro': 'f1_macro',
        'f1_weighted': 'f1_weighted'
    }
    
    cv_results = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1, return_train_score=False)
    
    metrics = {}
    for metric_name in scoring.keys():
        scores = cv_results[f'test_{metric_name}']
        mean_score = scores.mean()
        std_score = scores.std()
        metrics[metric_name] = float(mean_score)
        log.info(f"{name} {metric_name}: {mean_score*100:.2f}% ± {std_score*100:.2f}%")
    
    return metrics


def evaluate_model(name: str, model, X_test: np.ndarray, y_test: list, encoder: LabelEncoder) -> tuple:
    """
    Enhanced evaluation with confusion matrix and classification report logging.
    Returns (accuracy, classification_report_dict, confusion_matrix).
    """
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    # Generate classification report as dict for MLflow logging
    class_report = classification_report(y_test, y_pred, target_names=encoder.classes_, output_dict=True)
    
    # Generate confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"\n{'='*60}")
    print(f"  Model: {name}  |  Test Accuracy: {acc*100:.2f}%")
    print("-" * 60)
    print(classification_report(y_test, y_pred, target_names=encoder.classes_))
    
    return float(acc), class_report, cm


def save_confusion_matrix(cm: np.ndarray, encoder: LabelEncoder, name: str, save_path: Path) -> Path:
    """
    Generate and save confusion matrix heatmap as PNG.
    Returns path to saved figure.
    """
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_,
        cbar_kws={'label': 'Count'}
    )
    plt.title(f'Confusion Matrix - {name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    cm_path = save_path / f"confusion_matrix_{name.replace(' ', '_').lower()}.png"
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    log.info(f"💾 Confusion matrix saved → {cm_path}")
    return cm_path


def train_all(X_train: np.ndarray, X_test: np.ndarray,
              y_train: list, y_test: list, encoder: LabelEncoder) -> tuple:
    log.info("🚀 Training models on semantic embeddings...")

    lr = LogisticRegression(
        C=5,
        max_iter=1000,
        solver="lbfgs",
        multi_class="multinomial",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    svc = SVC(
        kernel="rbf",
        C=10,
        probability=True,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )

    models  = {"LogisticRegression": lr, "SVC (RBF)": svc}
    results = {}

    for name, model in models.items():
        log.info(f"\n── {name} ──")
        
        # Enhanced CV with multiple metrics
        cv_metrics = cross_validate_model(model, X_train, y_train, name)
        
        # Fit model
        model.fit(X_train, y_train)
        
        # Enhanced evaluation with confusion matrix and classification report
        test_acc, class_report, cm = evaluate_model(name, model, X_test, y_test, encoder)
        
        # Save confusion matrix as PNG
        cm_path = save_confusion_matrix(cm, encoder, name, MODELS_DIR)

        if MLFLOW_AVAILABLE:
            with mlflow.start_run(run_name=name, nested=True):
                # Log parameters
                mlflow.log_param("model_type", name)
                mlflow.log_param("embedding_model", ST_MODEL_NAME)
                mlflow.log_param("class_weight", "balanced")
                
                # Log CV metrics (all metrics from cross_validate)
                for metric_name, metric_value in cv_metrics.items():
                    mlflow.log_metric(f"cv_{metric_name}", metric_value)
                
                # Log test accuracy
                mlflow.log_metric("test_accuracy", test_acc)
                
                # Log classification report as JSON artifact
                class_report_path = MODELS_DIR / f"classification_report_{name.replace(' ', '_').lower()}.json"
                with open(class_report_path, 'w') as f:
                    json.dump(class_report, f, indent=2)
                mlflow.log_artifact(str(class_report_path))
                
                # Log confusion matrix PNG
                mlflow.log_artifact(str(cm_path))
                
                # Log model
                mlflow.sklearn.log_model(model, artifact_path=name)

        results[name] = (model, test_acc, cv_metrics['accuracy'])

    best_name, (best_model, best_acc, best_cv) = max(
        results.items(), key=lambda x: x[1][1]
    )

    print(f"\n{'='*60}")
    print(f"  ✅ BEST MODEL:      {best_name}")
    print(f"  Test Accuracy:      {best_acc*100:.2f}%")
    print(f"  Cross-Val Accuracy: {best_cv*100:.2f}%")
    print(f"{'='*60}\n")

    return best_model, best_name, best_acc


# ─── Step 6: Save ─────────────────────────────────────────────────────────────
def save_artifacts(model, encoder: LabelEncoder) -> None:
    model.st_model_name_ = ST_MODEL_NAME
    joblib.dump(model,   CLASSIFIER_PATH)
    joblib.dump(encoder, ENCODER_PATH)
    log.info(f"💾 Classifier    → {CLASSIFIER_PATH}")
    log.info(f"💾 Label encoder → {ENCODER_PATH}")
    log.info(f"ℹ️  Embedding model: {ST_MODEL_NAME}")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    print("\n" + "="*60)
    print("  AI Resume Screener — Final Training Pipeline")
    print(f"  Encoder:  {ST_MODEL_NAME} (768-dim)")
    print(f"  Dataset:  resumes_final.csv (merged + deduplicated)")
    print("="*60 + "\n")

    if MLFLOW_AVAILABLE:
        mlflow.set_experiment("ai-resume-screener-v3-final")

    ctx = mlflow.start_run(run_name="final_pipeline") if MLFLOW_AVAILABLE else nullcontext()

    with ctx:
        df          = load_data(DATA_PATH)
        df          = preprocess(df)
        df          = filter_categories(df, MIN_SAMPLES)

        encoder     = LabelEncoder()
        df["label"] = encoder.fit_transform(df["category"])
        log.info(f"🏷️  {len(encoder.classes_)} categories: {list(encoder.classes_)}")

        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            df["cleaned"].tolist(),
            df["label"].tolist(),
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=df["label"],
        )
        log.info(f"Train: {len(X_train_raw)} | Test: {len(X_test_raw)}")

        all_embeds  = get_embeddings(
            X_train_raw + X_test_raw, ST_MODEL_NAME, EMBEDDINGS_CACHE
        )
        X_train_emb = all_embeds[:len(X_train_raw)]
        X_test_emb  = all_embeds[len(X_train_raw):]

        best_model, best_name, best_acc = train_all(
            X_train_emb, X_test_emb, y_train, y_test, encoder
        )

        if MLFLOW_AVAILABLE:
            mlflow.log_metric("best_test_accuracy",    best_acc)
            mlflow.log_param("best_model",             best_name)
            mlflow.log_param("embedding_model",        ST_MODEL_NAME)
            mlflow.log_param("total_categories",       len(encoder.classes_))
            mlflow.log_param("total_training_samples", len(X_train_raw))

        print("="*60)
        if best_acc < TARGET_ACCURACY:
            log.warning(f"Accuracy {best_acc*100:.2f}% below {TARGET_ACCURACY*100:.0f}% target.")
        else:
            log.info(f"🎉 SUCCESS! {best_acc*100:.2f}% with {best_name}!")
        print("="*60 + "\n")

        save_artifacts(best_model, encoder)
        log.info("✅ Done! Run: streamlit run app/streamlit_app.py\n")


if __name__ == "__main__":
    main()
