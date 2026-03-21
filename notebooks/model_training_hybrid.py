"""
notebooks/model_training_hybrid.py
-----------------------------------
Enhanced training pipeline with hybrid features:
- Semantic embeddings (sentence-transformers)
- TF-IDF features (ngrams, sublinear_tf)
- Structured features (years, education, skills)

This script combines all three feature types to maximize model accuracy.

Run from project root:
    python notebooks/model_training_hybrid.py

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

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sentence_transformers import SentenceTransformer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import json
from scipy.sparse import hstack as sparse_hstack

warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.preprocessor import clean_text
from feature_engineering import extract_structured_features, extract_features_batch

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH        = PROJECT_ROOT / "data" / "resumes_final.csv"
MODELS_DIR       = PROJECT_ROOT / "models"
CACHE_DIR        = PROJECT_ROOT / "models" / "cache"
REPORTS_DIR      = PROJECT_ROOT / "reports"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

CLASSIFIER_PATH  = MODELS_DIR / "classifier_hybrid.pkl"
ENCODER_PATH     = MODELS_DIR / "label_encoder.pkl"
VECTORIZER_PATH  = MODELS_DIR / "tfidf_vectorizer.pkl"
SCALER_PATH      = MODELS_DIR / "feature_scaler.pkl"
EMBEDDINGS_CACHE = CACHE_DIR  / "embeddings_mpnet.npz"
TFIDF_CACHE      = CACHE_DIR  / "tfidf_features.npz"

# ─── Config ───────────────────────────────────────────────────────────────────
ST_MODEL_NAME   = "all-mpnet-base-v2"
MIN_SAMPLES     = 50
TARGET_ACCURACY = 0.85
TEST_SIZE       = 0.2
RANDOM_STATE    = 42

# TF-IDF Config (optimized for resume text)
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.95

# ─── MLflow ───────────────────────────────────────────────────────────────────
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
    log.info("✅ MLflow detected.")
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


# ─── Step 3: Filter ───────────────────────────────────────────────────────────
def filter_categories(df: pd.DataFrame, min_samples: int) -> pd.DataFrame:
    log.info(f"🔍 Filtering categories < {min_samples} samples...")
    counts  = df["category"].value_counts()
    dropped = counts[counts < min_samples].index.tolist()
    if dropped:
        log.warning(f"Dropping: {dropped}")
        df = df[~df["category"].isin(dropped)].copy()
    log.info(f"Remaining: {len(df)} resumes, {df['category'].nunique()} categories.")
    return df


# ─── Step 4: Hybrid Features ──────────────────────────────────────────────────
def get_embeddings(texts: list, model_name: str, cache_path: Path) -> np.ndarray:
    """Get sentence-transformer embeddings (768-dim semantic features)."""
    if cache_path.exists():
        log.info(f"📦 Loading cached embeddings: {cache_path}")
        cached = np.load(cache_path, allow_pickle=True)
        if int(cached["n_texts"]) == len(texts):
            log.info(f"Cache hit! Shape: {cached['embeddings'].shape}")
            return cached["embeddings"]
        log.info("Cache mismatch — re-encoding...")

    log.info(f"🤖 Encoding {len(texts)} resumes with {model_name}...")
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


def get_tfidf_features(texts: list, vectorizer: TfidfVectorizer = None, fit: bool = True) -> tuple:
    """
    Get TF-IDF features (sparse matrix).
    Returns (features, fitted_vectorizer).
    """
    log.info("📝 Extracting TF-IDF features...")
    
    if vectorizer is None:
        vectorizer = TfidfVectorizer(
            max_features=TFIDF_MAX_FEATURES,
            ngram_range=TFIDF_NGRAM_RANGE,
            min_df=TFIDF_MIN_DF,
            max_df=TFIDF_MAX_DF,
            sublinear_tf=True,  # Critical for production: 1 + log(tf)
            norm='l2',
            lowercase=True,
            stop_words='english'
        )
    
    if fit:
        tfidf_features = vectorizer.fit_transform(texts)
        log.info(f"TF-IDF fitted: {tfidf_features.shape} ({tfidf_features.nnz} non-zero)")
    else:
        tfidf_features = vectorizer.transform(texts)
        log.info(f"TF-IDF transformed: {tfidf_features.shape}")
    
    return tfidf_features, vectorizer


def get_structured_features(texts: list, scaler: StandardScaler = None, fit: bool = True) -> tuple:
    """
    Extract structured numeric features and scale.
    Returns (scaled_features, fitted_scaler).
    """
    log.info("🔢 Extracting structured features (years, education, skills)...")
    
    # Extract features for all texts
    feature_dicts = extract_features_batch(texts)
    
    # Convert to DataFrame for easy manipulation
    features_df = pd.DataFrame(feature_dicts)
    feature_matrix = features_df.values
    
    log.info(f"Structured features: {feature_matrix.shape} | Columns: {list(features_df.columns)}")
    
    # Scale features
    if scaler is None:
        scaler = StandardScaler()
    
    if fit:
        scaled_features = scaler.fit_transform(feature_matrix)
    else:
        scaled_features = scaler.transform(feature_matrix)
    
    return scaled_features, scaler


def build_hybrid_features(texts: list, 
                         vectorizer: TfidfVectorizer = None,
                         scaler: StandardScaler = None,
                         st_embeddings: np.ndarray = None,
                         fit: bool = True) -> tuple:
    """
    Combine embeddings + TF-IDF + structured features.
    Returns (combined_features, vectorizer, scaler).
    """
    log.info("🔗 Building hybrid feature matrix...")
    
    # 1. Semantic embeddings (already computed)
    if st_embeddings is None:
        raise ValueError("Embeddings must be pre-computed")
    
    # 2. TF-IDF features
    tfidf_features, vectorizer = get_tfidf_features(texts, vectorizer, fit=fit)
    
    # 3. Structured features
    structured_features, scaler = get_structured_features(texts, scaler, fit=fit)
    
    # 4. Concatenate all features
    # - Embeddings: dense (n_samples, 768)
    # - TF-IDF: sparse (n_samples, max_features)
    # - Structured: dense (n_samples, n_features)
    
    # Convert sparse TF-IDF to dense for concatenation
    tfidf_dense = tfidf_features.toarray()
    
    # Concatenate: embeddings + tfidf + structured
    combined = np.hstack([st_embeddings, tfidf_dense, structured_features])
    
    log.info(f"✅ Hybrid features: {combined.shape}")
    log.info(f"   - Embeddings:  {st_embeddings.shape}")
    log.info(f"   - TF-IDF:      {tfidf_dense.shape}")
    log.info(f"   - Structured:  {structured_features.shape}")
    
    return combined, vectorizer, scaler


# ─── Step 5: Train ────────────────────────────────────────────────────────────
def cross_validate_model(model, X: np.ndarray, y: list, name: str) -> dict:
    """Enhanced CV tracking accuracy, macro-F1, weighted-F1, precision, recall."""
    log.info(f"🔄 5-fold CV: {name}...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    
    scoring = {
        'accuracy': 'accuracy',
        'precision_macro': 'precision_macro',
        'recall_macro': 'recall_macro',
        'f1_macro': 'f1_macro',
        'f1_weighted': 'f1_weighted',
        'balanced_accuracy': 'balanced_accuracy'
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
    """Enhanced evaluation with confusion matrix and classification report."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    class_report = classification_report(y_test, y_pred, target_names=encoder.classes_, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"\n{'='*60}")
    print(f"  Model: {name}  |  Test Accuracy: {acc*100:.2f}%")
    print("-" * 60)
    print(classification_report(y_test, y_pred, target_names=encoder.classes_))
    
    return float(acc), class_report, cm


def save_confusion_matrix(cm: np.ndarray, encoder: LabelEncoder, name: str, save_path: Path) -> Path:
    """Generate and save confusion matrix heatmap."""
    plt.figure(figsize=(16, 14))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_,
        cbar_kws={'label': 'Count'}
    )
    plt.title(f'Confusion Matrix - {name} (Hybrid Features)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    cm_path = save_path / f"confusion_matrix_hybrid_{name.replace(' ', '_').lower()}.png"
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    log.info(f"💾 Confusion matrix saved → {cm_path}")
    return cm_path


def train_all(X_train: np.ndarray, X_test: np.ndarray,
              y_train: list, y_test: list, encoder: LabelEncoder) -> tuple:
    log.info("🚀 Training models on HYBRID features...")

    # Models to try
    models = {
        "LogisticRegression": LogisticRegression(
            C=5,
            max_iter=2000,
            solver="lbfgs",
            multi_class="multinomial",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "SVC (RBF)": SVC(
            kernel="rbf",
            C=10,
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=30,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.1,
            max_depth=10,
            random_state=RANDOM_STATE,
        ),
    }

    results = {}

    for name, model in models.items():
        log.info(f"\n── {name} ──")
        
        cv_metrics = cross_validate_model(model, X_train, y_train, name)
        model.fit(X_train, y_train)
        test_acc, class_report, cm = evaluate_model(name, model, X_test, y_test, encoder)
        
        cm_path = save_confusion_matrix(cm, encoder, name, MODELS_DIR)

        if MLFLOW_AVAILABLE:
            with mlflow.start_run(run_name=f"Hybrid_{name}", nested=True):
                mlflow.log_param("model_type", name)
                mlflow.log_param("features", "hybrid (embeddings+tfidf+structured)")
                mlflow.log_param("embedding_model", ST_MODEL_NAME)
                mlflow.log_param("tfidf_max_features", TFIDF_MAX_FEATURES)
                mlflow.log_param("tfidf_ngram_range", str(TFIDF_NGRAM_RANGE))
                mlflow.log_param("class_weight", "balanced")
                
                for metric_name, metric_value in cv_metrics.items():
                    mlflow.log_metric(f"cv_{metric_name}", metric_value)
                
                mlflow.log_metric("test_accuracy", test_acc)
                
                class_report_path = REPORTS_DIR / f"classification_report_hybrid_{name.replace(' ', '_').lower()}.json"
                with open(class_report_path, 'w') as f:
                    json.dump(class_report, f, indent=2)
                mlflow.log_artifact(str(class_report_path))
                mlflow.log_artifact(str(cm_path))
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
def save_artifacts(model, encoder: LabelEncoder, vectorizer: TfidfVectorizer, scaler: StandardScaler) -> None:
    model.st_model_name_ = ST_MODEL_NAME
    joblib.dump(model, CLASSIFIER_PATH)
    joblib.dump(encoder, ENCODER_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(scaler, SCALER_PATH)
    log.info(f"💾 Hybrid classifier → {CLASSIFIER_PATH}")
    log.info(f"💾 Label encoder     → {ENCODER_PATH}")
    log.info(f"💾 TF-IDF vectorizer → {VECTORIZER_PATH}")
    log.info(f"💾 Feature scaler    → {SCALER_PATH}")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    print("\n" + "="*60)
    print("  AI Resume Screener — HYBRID Features Training")
    print(f"  Features: Embeddings + TF-IDF + Structured")
    print("="*60 + "\n")

    if MLFLOW_AVAILABLE:
        mlflow.set_experiment("ai-resume-screener-hybrid")

    ctx = mlflow.start_run(run_name="hybrid_pipeline") if MLFLOW_AVAILABLE else nullcontext()

    with ctx:
        df = load_data(DATA_PATH)
        df = preprocess(df)
        df = filter_categories(df, MIN_SAMPLES)

        encoder = LabelEncoder()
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

        # Get embeddings for all (train + test)
        all_embeds = get_embeddings(
            X_train_raw + X_test_raw, ST_MODEL_NAME, EMBEDDINGS_CACHE
        )
        train_embeds = all_embeds[:len(X_train_raw)]
        test_embeds = all_embeds[len(X_train_raw):]

        # Build hybrid features
        X_train_hybrid, vectorizer, scaler = build_hybrid_features(
            X_train_raw, st_embeddings=train_embeds, fit=True
        )
        X_test_hybrid, _, _ = build_hybrid_features(
            X_test_raw, vectorizer=vectorizer, scaler=scaler, 
            st_embeddings=test_embeds, fit=False
        )

        # Train models
        best_model, best_name, best_acc = train_all(
            X_train_hybrid, X_test_hybrid, y_train, y_test, encoder
        )

        if MLFLOW_AVAILABLE:
            mlflow.log_metric("best_test_accuracy", best_acc)
            mlflow.log_param("best_model", best_name)
            mlflow.log_param("feature_dim", X_train_hybrid.shape[1])

        print("="*60)
        if best_acc < TARGET_ACCURACY:
            log.warning(f"Accuracy {best_acc*100:.2f}% below {TARGET_ACCURACY*100:.0f}% target.")
        else:
            log.info(f"🎉 SUCCESS! {best_acc*100:.2f}% with {best_name}!")
        print("="*60 + "\n")

        save_artifacts(best_model, encoder, vectorizer, scaler)
        log.info("✅ Done!\n")


if __name__ == "__main__":
    main()
