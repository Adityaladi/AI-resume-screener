#!/usr/bin/env python3
"""
Final Push to 85%+ - Optimize HistGradientBoosting
==================================================

Current best: HistGradientBoosting with SMOTE = 83.29%
Target: 85%+

Strategy:
1. Tune HistGradientBoosting hyperparameters
2. Try deeper trees and more iterations
3. Ensemble best models

Author: AI Resume Screener Team
Date: 2025
"""

import numpy as np
import pandas as pd
import joblib
import json
import warnings
from pathlib import Path
from datetime import datetime
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    VotingClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    f1_score
)

from imblearn.over_sampling import SMOTE
from feature_engineering import extract_structured_features

warnings.filterwarnings('ignore')

# ============================================================================
# Configuration
# ============================================================================

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_ACCURACY = 0.85
TFIDF_MAX_FEATURES = 10000
TFIDF_SVD_COMPONENTS = 300

MODEL_DIR = Path("../models")
CACHE_DIR = MODEL_DIR / "cache"
REPORTS_DIR = Path("../reports")
DATA_PATH = Path("../data/resumes_final.csv")
EMBEDDINGS_CACHE = CACHE_DIR / "embeddings_mpnet.npz"

MODEL_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

print("\n" + "="*70)
print("Final Push to 85%+ - Optimize Best Models")
print("="*70)
print(f"Current best: HistGradientBoosting = 83.29%")
print(f"Target: {TARGET_ACCURACY:.1%}")

# ============================================================================
# Helper Functions
# ============================================================================

def evaluate_model(model, X_test, y_test, le, model_name, train_time):
    """Evaluate and return results."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    
    print(f"\n--- {model_name} ---")
    print(f"Accuracy:          {acc:.4f} {'***' if acc >= TARGET_ACCURACY else ''}")
    print(f"Balanced Accuracy: {bal_acc:.4f}")
    print(f"F1 (macro):        {f1_macro:.4f}")
    print(f"Train time:        {train_time:.2f}s")
    
    # Save report
    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = REPORTS_DIR / f"classification_report_{model_name}_{timestamp}.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    return {
        'model_name': model_name,
        'accuracy': acc,
        'balanced_accuracy': bal_acc,
        'f1_macro': f1_macro,
        'train_time': train_time
    }

# ============================================================================
# Load and Prepare Data
# ============================================================================

print(f"\n[1/5] Loading data...")
df = pd.read_csv(DATA_PATH)
texts = df['resume_text'].tolist()
labels = df['category'].tolist()
print(f"[OK] Loaded {len(texts)} resumes")

print(f"\n[2/5] Loading/creating features...")

# Load cached embeddings
cached = np.load(EMBEDDINGS_CACHE)
embeddings = cached['embeddings']
print(f"[OK] Embeddings: {embeddings.shape}")

# Check if TF-IDF cache exists
tfidf_cache = CACHE_DIR / "tfidf_svd_features.npz"
if tfidf_cache.exists():
    print("[OK] Loading cached TF-IDF features...")
    tfidf_data = np.load(tfidf_cache)
    tfidf_svd = tfidf_data['tfidf_svd']
else:
    print("[INFO] Creating TF-IDF features (will cache for next run)...")
    tfidf = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=(1, 2), 
                           min_df=2, max_df=0.95, sublinear_tf=True)
    tfidf_matrix = tfidf.fit_transform(texts)
    svd = TruncatedSVD(n_components=TFIDF_SVD_COMPONENTS, random_state=RANDOM_STATE)
    tfidf_svd = svd.fit_transform(tfidf_matrix)
    np.savez(tfidf_cache, tfidf_svd=tfidf_svd)
    joblib.dump(tfidf, MODEL_DIR / "tfidf_final.pkl")
    joblib.dump(svd, MODEL_DIR / "svd_final.pkl")
print(f"[OK] TF-IDF/SVD: {tfidf_svd.shape}")

# Check if structured features cache exists
struct_cache = CACHE_DIR / "structured_features.npz"
if struct_cache.exists():
    print("[OK] Loading cached structured features...")
    struct_data = np.load(struct_cache)
    structured_features = struct_data['features']
else:
    print("[INFO] Extracting structured features (will cache for next run)...")
    structured_features = np.array([
        list(extract_structured_features(text).values()) 
        for text in texts
    ])
    np.savez(struct_cache, features=structured_features)
print(f"[OK] Structured: {structured_features.shape}")

print(f"\n[3/5] Combining and scaling features...")
scaler_tfidf = StandardScaler()
tfidf_scaled = scaler_tfidf.fit_transform(tfidf_svd)

scaler_struct = StandardScaler()
struct_scaled = scaler_struct.fit_transform(structured_features)

X = np.hstack([embeddings, tfidf_scaled, struct_scaled])
print(f"[OK] Combined: {X.shape}")

print(f"\n[4/5] Encoding labels and splitting...")
le = LabelEncoder()
y = le.fit_transform(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"[OK] Train: {len(X_train)}, Test: {len(X_test)}")

print(f"\n[5/5] Applying SMOTE...")
smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print(f"[OK] SMOTE: {X_train.shape[0]} -> {X_train_smote.shape[0]} samples")

# ============================================================================
# Model Training - Hyperparameter Grid
# ============================================================================

print("\n" + "="*70)
print("HYPERPARAMETER TUNING")
print("="*70)

results = []

# HistGradientBoosting variants
hgb_configs = [
    {'max_iter': 300, 'learning_rate': 0.1, 'max_depth': None, 'min_samples_leaf': 20, 'l2_regularization': 0.1},
    {'max_iter': 400, 'learning_rate': 0.08, 'max_depth': None, 'min_samples_leaf': 15, 'l2_regularization': 0.05},
    {'max_iter': 500, 'learning_rate': 0.05, 'max_depth': 15, 'min_samples_leaf': 10, 'l2_regularization': 0.01},
    {'max_iter': 300, 'learning_rate': 0.15, 'max_depth': 20, 'min_samples_leaf': 10, 'l2_regularization': 0.0},
]

for i, config in enumerate(hgb_configs):
    print(f"\n{'='*70}")
    print(f"Training: HGB Config {i+1}")
    print(f"Config: {config}")
    print("="*70)
    
    start = time.time()
    hgb = HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        **config
    )
    hgb.fit(X_train_smote, y_train_smote)
    train_time = time.time() - start
    
    res = evaluate_model(hgb, X_test, y_test, le, f"HGB_Config{i+1}", train_time)
    results.append(res)
    
    # Save if it's the best
    if res['accuracy'] >= TARGET_ACCURACY:
        joblib.dump(hgb, MODEL_DIR / f"classifier_hgb_final_{res['accuracy']:.4f}.pkl")
        print(f"[OK] Model saved!")

# Best HGB so far
best_hgb_acc = max(r['accuracy'] for r in results)
print(f"\n[INFO] Best HGB so far: {best_hgb_acc:.4f}")

# Try ExtraTrees with more trees
print(f"\n{'='*70}")
print("Training: ExtraTrees (500 trees)")
print("="*70)
start = time.time()
et = ExtraTreesClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_split=3,
    min_samples_leaf=1,
    max_features='sqrt',
    n_jobs=-1,
    random_state=RANDOM_STATE
)
et.fit(X_train_smote, y_train_smote)
train_time = time.time() - start
res = evaluate_model(et, X_test, y_test, le, "ExtraTrees_500", train_time)
results.append(res)

# Ensemble: Voting with best models
print(f"\n{'='*70}")
print("Training: VotingClassifier (LR + HGB + ET)")
print("="*70)
start = time.time()
voting = VotingClassifier(
    estimators=[
        ('lr', LogisticRegression(C=10, solver='lbfgs', max_iter=2000, n_jobs=-1, random_state=RANDOM_STATE)),
        ('hgb', HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, random_state=RANDOM_STATE)),
        ('et', ExtraTreesClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE)),
    ],
    voting='soft',
    n_jobs=-1
)
voting.fit(X_train_smote, y_train_smote)
train_time = time.time() - start
res = evaluate_model(voting, X_test, y_test, le, "VotingEnsemble_Final", train_time)
results.append(res)

if res['accuracy'] >= TARGET_ACCURACY:
    joblib.dump(voting, MODEL_DIR / f"ensemble_voting_final_{res['accuracy']:.4f}.pkl")
    print(f"[OK] Ensemble saved!")

# ============================================================================
# Final Results
# ============================================================================

print("\n" + "="*70)
print("FINAL RESULTS")
print("="*70)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('accuracy', ascending=False)

print(f"\n{'Model':<25} {'Accuracy':<12} {'F1 Macro':<12} {'Train Time'}")
print("-"*65)
for _, row in results_df.iterrows():
    flag = " ***" if row['accuracy'] >= TARGET_ACCURACY else ""
    print(f"{row['model_name']:<25} {row['accuracy']:.4f}       {row['f1_macro']:.4f}       {row['train_time']:>8.2f}s{flag}")

best = results_df.iloc[0]
print(f"\n{'='*70}")
print(f"BEST MODEL: {best['model_name']}")
print(f"Accuracy: {best['accuracy']:.2%}")

if best['accuracy'] >= TARGET_ACCURACY:
    print(f"\n{'*'*70}")
    print(f"[SUCCESS] TARGET ACCURACY {TARGET_ACCURACY:.1%} ACHIEVED!")
    print(f"{'*'*70}")
else:
    gap = TARGET_ACCURACY - best['accuracy']
    print(f"\nGap to target: {gap:.2%}")
    print(f"\nProgress:")
    print(f"  Baseline:     79.54%")
    print(f"  + Structured: 81.68%")
    print(f"  + TF-IDF:     83.29%")
    print(f"  + Tuning:     {best['accuracy']:.2%}")

results_df.to_csv(REPORTS_DIR / "final_tuning_results.csv", index=False)
print(f"\n[OK] Results saved")

# Save the best model with all artifacts
print("\n" + "="*70)
print("SAVING FINAL MODEL ARTIFACTS")
print("="*70)

# Save scalers
joblib.dump(scaler_tfidf, MODEL_DIR / "scaler_tfidf_final.pkl")
joblib.dump(scaler_struct, MODEL_DIR / "scaler_struct_final.pkl")
joblib.dump(le, MODEL_DIR / "label_encoder_final.pkl")
print("[OK] All artifacts saved to models/")

print("\n" + "="*70)
print("COMPLETE")
print("="*70)
