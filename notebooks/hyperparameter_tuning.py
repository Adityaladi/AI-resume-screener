"""
Hyperparameter Tuning for AI Resume Screener
==============================================

Performs RandomizedSearchCV to optimize:
1. LogisticRegression (C parameter, solver)
2. SVC (C parameter, kernel type, gamma)

Uses hybrid features: embeddings + TF-IDF + structured features
Logs all experiments to MLflow for tracking and reproducibility

Target: 85%+ test accuracy
Author: AI Resume Screener Team
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    make_scorer,
    f1_score
)
from scipy.stats import loguniform

from sentence_transformers import SentenceTransformer

# Import feature engineering module
sys.path.append(str(Path(__file__).parent))
from feature_engineering import extract_structured_features

warnings.filterwarnings('ignore')

# ===========================
# Configuration
# ===========================

RANDOM_STATE = 42
CV_FOLDS = 5
N_ITER_SEARCH = 100  # RandomizedSearchCV iterations
TEST_SIZE = 0.2
TARGET_ACCURACY = 0.85

# Model names
ST_MODEL_NAME = "all-mpnet-base-v2"
EXPERIMENT_NAME = "ai-resume-screener-hyperparameter-tuning"

# File paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
CACHE_DIR = MODELS_DIR / "cache"

# Create directories
REPORTS_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

# Input/output paths
DATA_PATH = DATA_DIR / "resumes_final.csv"
EMBEDDINGS_CACHE = CACHE_DIR / "embeddings_mpnet.npz"
TFIDF_CACHE = CACHE_DIR / "tfidf_features.npz"

# Output paths
BEST_LR_PATH = MODELS_DIR / "classifier_lr_tuned.pkl"
BEST_SVC_PATH = MODELS_DIR / "classifier_svc_tuned.pkl"
TFIDF_VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer_tuned.pkl"
FEATURE_SCALER_PATH = MODELS_DIR / "feature_scaler_tuned.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder_tuned.pkl"

# TF-IDF configuration
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.95

print("=" * 80)
print("AI RESUME SCREENER - HYPERPARAMETER TUNING")
print("=" * 80)
print(f"Random State: {RANDOM_STATE}")
print(f"CV Folds: {CV_FOLDS}")
print(f"RandomizedSearchCV Iterations: {N_ITER_SEARCH}")
print(f"Target Accuracy: {TARGET_ACCURACY * 100}%")
print(f"Data: {DATA_PATH}")
print("=" * 80)


# ===========================
# Load and Prepare Data
# ===========================

print("\n[1/7] Loading dataset...")
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        f"Run notebooks/data_pipeline.py first to generate resumes_final.csv"
    )

df = pd.read_csv(DATA_PATH)
print(f"✓ Loaded {len(df)} resumes")
print(f"✓ Categories: {df['Category'].nunique()}")
print(f"✓ Category distribution:\n{df['Category'].value_counts()}")

X_text = df['Resume'].values
y = df['Category'].values


# ===========================
# Label Encoding
# ===========================

print("\n[2/7] Encoding labels...")
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
print(f"✓ Encoded {len(label_encoder.classes_)} classes")


# ===========================
# Feature Extraction
# ===========================

print("\n[3/7] Building hybrid features...")

# --- Semantic Embeddings ---
print("   [3.1] Generating semantic embeddings...")
if EMBEDDINGS_CACHE.exists():
    print(f"   ✓ Loading cached embeddings from {EMBEDDINGS_CACHE}")
    embeddings = np.load(EMBEDDINGS_CACHE)['embeddings']
else:
    print(f"   → Computing embeddings with {ST_MODEL_NAME}...")
    model_st = SentenceTransformer(ST_MODEL_NAME)
    embeddings = model_st.encode(
        X_text,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    # Cache embeddings
    np.savez_compressed(EMBEDDINGS_CACHE, embeddings=embeddings)
    print(f"   ✓ Cached embeddings to {EMBEDDINGS_CACHE}")

print(f"   ✓ Embeddings shape: {embeddings.shape}")


# --- TF-IDF Features ---
print("   [3.2] Generating TF-IDF features...")
if TFIDF_CACHE.exists():
    print(f"   ✓ Loading cached TF-IDF features from {TFIDF_CACHE}")
    tfidf_features = np.load(TFIDF_CACHE)['tfidf']
    tfidf_vectorizer = joblib.load(TFIDF_VECTORIZER_PATH)
else:
    print(f"   → Fitting TF-IDF vectorizer (max_features={TFIDF_MAX_FEATURES}, ngram_range={TFIDF_NGRAM_RANGE})...")
    tfidf_vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        max_df=TFIDF_MAX_DF,
        sublinear_tf=True,  # Use 1 + log(tf) scaling
        norm='l2',
        use_idf=True,
        smooth_idf=True
    )
    tfidf_features = tfidf_vectorizer.fit_transform(X_text).toarray()
    
    # Cache TF-IDF
    np.savez_compressed(TFIDF_CACHE, tfidf=tfidf_features)
    joblib.dump(tfidf_vectorizer, TFIDF_VECTORIZER_PATH)
    print(f"   ✓ Cached TF-IDF features to {TFIDF_CACHE}")

print(f"   ✓ TF-IDF shape: {tfidf_features.shape}")


# --- Structured Features ---
print("   [3.3] Extracting structured features...")
structured_features = []
for text in X_text:
    features = extract_structured_features(text)
    structured_features.append([
        features['years_mentioned'],
        features['has_phd'],
        features['has_masters'],
        features['has_bachelors'],
        features['tech_skill_count'],
        features['soft_skill_count'],
        features['action_verb_count'],
        features['section_count'],
        features['skill_density'],
        features['avg_sentence_length'],
        features['has_certifications'],
        features['numeric_mentions']
    ])

structured_features = np.array(structured_features)
print(f"   ✓ Structured features shape: {structured_features.shape}")

# Scale structured features
scaler = StandardScaler()
structured_scaled = scaler.fit_transform(structured_features)
joblib.dump(scaler, FEATURE_SCALER_PATH)
print(f"   ✓ Saved feature scaler to {FEATURE_SCALER_PATH}")


# --- Combine Features ---
print("   [3.4] Combining features...")
X_combined = np.hstack([
    embeddings,           # (n, 768)
    tfidf_features,       # (n, 10000)
    structured_scaled     # (n, 12)
])
print(f"   ✓ Combined features shape: {X_combined.shape}")
print(f"   ✓ Feature breakdown: embeddings(768) + TF-IDF({TFIDF_MAX_FEATURES}) + structured(12) = {X_combined.shape[1]}")


# ===========================
# Train/Test Split
# ===========================

print("\n[4/7] Splitting data...")
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X_combined, y_encoded,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_encoded
)
print(f"✓ Train: {X_train.shape[0]} samples")
print(f"✓ Test: {X_test.shape[0]} samples")


# ===========================
# MLflow Setup
# ===========================

print("\n[5/7] Setting up MLflow...")
mlflow.set_experiment(EXPERIMENT_NAME)
print(f"✓ Experiment: {EXPERIMENT_NAME}")


# ===========================
# Hyperparameter Tuning
# ===========================

print("\n[6/7] Hyperparameter tuning...")

cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

# Scoring metrics
scoring = {
    'accuracy': 'accuracy',
    'f1_macro': 'f1_macro',
    'f1_weighted': 'f1_weighted',
    'balanced_accuracy': 'balanced_accuracy'
}


# --- Logistic Regression ---
print("\n   [6.1] Tuning LogisticRegression...")
print(f"   → Running RandomizedSearchCV with {N_ITER_SEARCH} iterations...")

param_dist_lr = {
    'C': loguniform(1e-3, 1e3),  # Log-uniform distribution from 0.001 to 1000
    'solver': ['lbfgs', 'liblinear', 'saga'],
    'penalty': ['l2'],
    'max_iter': [1000],
    'class_weight': ['balanced']
}

lr_base = LogisticRegression(random_state=RANDOM_STATE)

random_search_lr = RandomizedSearchCV(
    estimator=lr_base,
    param_distributions=param_dist_lr,
    n_iter=N_ITER_SEARCH,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    random_state=RANDOM_STATE,
    verbose=1
)

start_time = time.time()
random_search_lr.fit(X_train, y_train)
lr_time = time.time() - start_time

print(f"   ✓ Tuning completed in {lr_time:.2f}s")
print(f"   ✓ Best params: {random_search_lr.best_params_}")
print(f"   ✓ Best CV score: {random_search_lr.best_score_:.4f}")

# Test set evaluation
lr_best = random_search_lr.best_estimator_
y_pred_lr = lr_best.predict(X_test)
lr_test_accuracy = accuracy_score(y_test, y_pred_lr)
lr_test_f1_macro = f1_score(y_test, y_pred_lr, average='macro')
lr_test_f1_weighted = f1_score(y_test, y_pred_lr, average='weighted')

print(f"   ✓ Test accuracy: {lr_test_accuracy:.4f} ({lr_test_accuracy * 100:.2f}%)")
print(f"   ✓ Test F1-macro: {lr_test_f1_macro:.4f}")
print(f"   ✓ Test F1-weighted: {lr_test_f1_weighted:.4f}")

# Log to MLflow
with mlflow.start_run(run_name="LogisticRegression_Tuned"):
    mlflow.log_params(random_search_lr.best_params_)
    mlflow.log_metric("cv_accuracy", random_search_lr.best_score_)
    mlflow.log_metric("test_accuracy", lr_test_accuracy)
    mlflow.log_metric("test_f1_macro", lr_test_f1_macro)
    mlflow.log_metric("test_f1_weighted", lr_test_f1_weighted)
    mlflow.log_metric("training_time_seconds", lr_time)
    mlflow.sklearn.log_model(lr_best, "model")

# Save model
joblib.dump(lr_best, BEST_LR_PATH)
print(f"   ✓ Saved tuned LR model to {BEST_LR_PATH}")


# --- Support Vector Classifier ---
print("\n   [6.2] Tuning SVC...")
print(f"   → Running RandomizedSearchCV with {N_ITER_SEARCH} iterations...")

param_dist_svc = {
    'C': loguniform(1e-2, 1e3),
    'kernel': ['rbf', 'linear'],
    'gamma': ['scale', 'auto'] + list(loguniform(1e-4, 1e-1).rvs(10, random_state=RANDOM_STATE)),
    'class_weight': ['balanced']
}

svc_base = SVC(random_state=RANDOM_STATE, probability=True)

random_search_svc = RandomizedSearchCV(
    estimator=svc_base,
    param_distributions=param_dist_svc,
    n_iter=N_ITER_SEARCH,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    random_state=RANDOM_STATE,
    verbose=1
)

start_time = time.time()
random_search_svc.fit(X_train, y_train)
svc_time = time.time() - start_time

print(f"   ✓ Tuning completed in {svc_time:.2f}s")
print(f"   ✓ Best params: {random_search_svc.best_params_}")
print(f"   ✓ Best CV score: {random_search_svc.best_score_:.4f}")

# Test set evaluation
svc_best = random_search_svc.best_estimator_
y_pred_svc = svc_best.predict(X_test)
svc_test_accuracy = accuracy_score(y_test, y_pred_svc)
svc_test_f1_macro = f1_score(y_test, y_pred_svc, average='macro')
svc_test_f1_weighted = f1_score(y_test, y_pred_svc, average='weighted')

print(f"   ✓ Test accuracy: {svc_test_accuracy:.4f} ({svc_test_accuracy * 100:.2f}%)")
print(f"   ✓ Test F1-macro: {svc_test_f1_macro:.4f}")
print(f"   ✓ Test F1-weighted: {svc_test_f1_weighted:.4f}")

# Log to MLflow
with mlflow.start_run(run_name="SVC_Tuned"):
    mlflow.log_params(random_search_svc.best_params_)
    mlflow.log_metric("cv_accuracy", random_search_svc.best_score_)
    mlflow.log_metric("test_accuracy", svc_test_accuracy)
    mlflow.log_metric("test_f1_macro", svc_test_f1_macro)
    mlflow.log_metric("test_f1_weighted", svc_test_f1_weighted)
    mlflow.log_metric("training_time_seconds", svc_time)
    mlflow.sklearn.log_model(svc_best, "model")

# Save model
joblib.dump(svc_best, BEST_SVC_PATH)
print(f"   ✓ Saved tuned SVC model to {BEST_SVC_PATH}")


# ===========================
# Save Label Encoder
# ===========================

joblib.dump(label_encoder, LABEL_ENCODER_PATH)
print(f"\n✓ Saved label encoder to {LABEL_ENCODER_PATH}")


# ===========================
# Final Summary
# ===========================

print("\n" + "=" * 80)
print("HYPERPARAMETER TUNING COMPLETE")
print("=" * 80)

# Determine best overall model
best_models = [
    ("LogisticRegression", lr_test_accuracy, lr_test_f1_macro, BEST_LR_PATH),
    ("SVC", svc_test_accuracy, svc_test_f1_macro, BEST_SVC_PATH)
]
best_models.sort(key=lambda x: x[1], reverse=True)  # Sort by test accuracy

print("\n📊 RESULTS SUMMARY")
print("-" * 80)
print(f"{'Model':<25} {'Test Acc':<12} {'F1-Macro':<12} {'Status':<20}")
print("-" * 80)

for model_name, test_acc, f1_macro, _ in best_models:
    status = "✓ TARGET MET" if test_acc >= TARGET_ACCURACY else "△ BELOW TARGET"
    print(f"{model_name:<25} {test_acc*100:>6.2f}%     {f1_macro:>6.4f}      {status}")

print("-" * 80)

best_model_name, best_acc, best_f1, best_path = best_models[0]
print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   Test Accuracy: {best_acc * 100:.2f}%")
print(f"   F1-Macro: {best_f1:.4f}")
print(f"   Saved to: {best_path}")

if best_acc >= TARGET_ACCURACY:
    print(f"\n✅ SUCCESS: Target accuracy {TARGET_ACCURACY * 100}%+ ACHIEVED!")
else:
    gap = (TARGET_ACCURACY - best_acc) * 100
    print(f"\n⚠️  GAP: {gap:.2f}% below target")
    print(f"   Next steps:")
    print(f"   1. Try ensemble methods (VotingClassifier, StackingClassifier)")
    print(f"   2. Implement SMOTE for class balancing")
    print(f"   3. Review category taxonomy (reduce merging)")
    print(f"   4. Augment training data")

print("\n" + "=" * 80)
print(f"📁 Saved artifacts:")
print(f"   - {BEST_LR_PATH}")
print(f"   - {BEST_SVC_PATH}")
print(f"   - {TFIDF_VECTORIZER_PATH}")
print(f"   - {FEATURE_SCALER_PATH}")
print(f"   - {LABEL_ENCODER_PATH}")
print("=" * 80)
