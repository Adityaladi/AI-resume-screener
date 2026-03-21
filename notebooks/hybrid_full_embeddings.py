#!/usr/bin/env python3
"""
Hybrid Full Embeddings - Optimized for 85%+ Accuracy
====================================================

This script combines:
1. Full embeddings (768 dims) - no SVD compression
2. Structured features (12 dims) - domain-specific signals
3. Optimized hyperparameters from baseline experiments

Key insight: SVD compression loses too much signal. Keep full embeddings.

Target: 85%+ accuracy
Baseline: 79.54% (LogisticRegression C=10 with raw embeddings only)

Author: AI Resume Screener Team
Date: 2025
"""

import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path
from datetime import datetime
import time

from sklearn.model_selection import train_test_split, cross_validate
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier,
    StackingClassifier,
    HistGradientBoostingClassifier,
    ExtraTreesClassifier
)
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    f1_score
)

from feature_engineering import extract_structured_features

import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# Configuration
# ============================================================================

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 3
TARGET_ACCURACY = 0.85

# Model paths
MODEL_DIR = Path("../models")
CACHE_DIR = MODEL_DIR / "cache"
REPORTS_DIR = Path("../reports")
DATA_PATH = Path("../data/resumes_final.csv")
EMBEDDINGS_CACHE = CACHE_DIR / "embeddings_mpnet.npz"

# Ensure directories exist
MODEL_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

print("\n" + "="*70)
print("Hybrid Full Embeddings - Optimized for 85%+ Accuracy")
print("="*70)
print(f"Target: {TARGET_ACCURACY:.1%}")
print(f"Strategy: Full embeddings (768) + Structured features (12)")

# ============================================================================
# Helper Functions
# ============================================================================

def save_confusion_matrix(y_true, y_pred, label_encoder, model_name, output_path):
    """Save confusion matrix as a heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    labels = label_encoder.classes_
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def evaluate_model(model, X_test, y_test, label_encoder, model_name, train_time):
    """Evaluate a trained model and save results."""
    print(f"\n{'='*70}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*70}")
    
    start = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start
    
    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    
    print(f"\nTest Metrics:")
    print(f"  Accuracy:          {acc:.4f}")
    print(f"  Balanced Accuracy: {bal_acc:.4f}")
    print(f"  F1 (macro):        {f1_macro:.4f}")
    print(f"  F1 (weighted):     {f1_weighted:.4f}")
    print(f"\nTiming:")
    print(f"  Train time:        {train_time:.2f}s")
    print(f"  Prediction time:   {pred_time:.2f}s")
    
    # Save classification report
    report = classification_report(y_test, y_pred, 
                                   target_names=label_encoder.classes_,
                                   output_dict=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = REPORTS_DIR / f"classification_report_{model_name}_{timestamp}.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"[OK] Classification report saved: {report_path}")
    
    # Save confusion matrix
    cm_path = MODEL_DIR / f"confusion_matrix_{model_name}_{timestamp}.png"
    save_confusion_matrix(y_test, y_pred, label_encoder, model_name, cm_path)
    print(f"[OK] Confusion matrix saved: {cm_path}")
    
    return {
        'model_name': model_name,
        'accuracy': acc,
        'balanced_accuracy': bal_acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'train_time': train_time,
        'pred_time': pred_time
    }


# ============================================================================
# Main Pipeline
# ============================================================================

# 1. Load data
print(f"\n[1/6] Loading data...")
df = pd.read_csv(DATA_PATH)
texts = df['resume_text'].tolist()
labels = df['category'].tolist()
print(f"[OK] Loaded {len(texts)} resumes with {len(set(labels))} categories")

# 2. Load embeddings (full 768 dims - no SVD!)
print(f"\n[2/6] Loading embeddings (full 768 dims - NO SVD)...")
cached = np.load(EMBEDDINGS_CACHE)
embeddings = cached['embeddings']
print(f"[OK] Loaded cached embeddings: {embeddings.shape}")

# 3. Extract structured features
print(f"\n[3/6] Extracting structured features...")
structured_features = np.array([
    list(extract_structured_features(text).values()) 
    for text in texts
])
print(f"[OK] Structured features: {structured_features.shape}")

# 4. Scale structured features
print(f"\n[4/6] Scaling structured features...")
scaler = StandardScaler()
structured_scaled = scaler.fit_transform(structured_features)
joblib.dump(scaler, MODEL_DIR / "scaler_structured_hybrid.pkl")
print(f"[OK] Scaler saved")

# 5. Combine features
print(f"\n[5/6] Combining features...")
X = np.hstack([embeddings, structured_scaled])
print(f"[OK] Combined features: {X.shape}")
print(f"    Embeddings: 768")
print(f"    Structured: {structured_features.shape[1]}")

# 6. Encode labels and split
print(f"\n[6/6] Encoding labels and splitting data...")
le = LabelEncoder()
y = le.fit_transform(labels)
joblib.dump(le, MODEL_DIR / "label_encoder_hybrid.pkl")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"[OK] Label encoder saved ({len(le.classes_)} classes)")
print(f"[OK] Train: {len(X_train)} samples, Test: {len(X_test)} samples")

# ============================================================================
# Model Training - Optimized Hyperparameters
# ============================================================================

print("\n" + "="*70)
print("TRAINING MODELS WITH OPTIMIZED HYPERPARAMETERS")
print("="*70)

results = []

# Model 1: LogisticRegression (best from baseline: C=10)
print(f"\n{'='*70}")
print("Training: LogisticRegression (C=10)")
print("="*70)
start = time.time()
lr = LogisticRegression(
    C=10.0,  # Optimized from baseline
    solver='lbfgs',
    max_iter=2000,
    n_jobs=-1,
    random_state=RANDOM_STATE
)
lr.fit(X_train, y_train)
train_time = time.time() - start
print(f"[OK] LogisticRegression trained in {train_time:.2f}s")
res = evaluate_model(lr, X_test, y_test, le, "LogisticRegression_C10", train_time)
results.append(res)
joblib.dump(lr, MODEL_DIR / "classifier_lr_c10_hybrid.pkl")
print(f"[OK] Model saved")

# Model 2: LogisticRegression (C=20, push regularization)
print(f"\n{'='*70}")
print("Training: LogisticRegression (C=20)")
print("="*70)
start = time.time()
lr20 = LogisticRegression(
    C=20.0,
    solver='lbfgs',
    max_iter=2000,
    n_jobs=-1,
    random_state=RANDOM_STATE
)
lr20.fit(X_train, y_train)
train_time = time.time() - start
print(f"[OK] LogisticRegression trained in {train_time:.2f}s")
res = evaluate_model(lr20, X_test, y_test, le, "LogisticRegression_C20", train_time)
results.append(res)
joblib.dump(lr20, MODEL_DIR / "classifier_lr_c20_hybrid.pkl")
print(f"[OK] Model saved")

# Model 3: RandomForest (optimized)
print(f"\n{'='*70}")
print("Training: RandomForest (n_estimators=200)")
print("="*70)
start = time.time()
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    n_jobs=-1,
    random_state=RANDOM_STATE
)
rf.fit(X_train, y_train)
train_time = time.time() - start
print(f"[OK] RandomForest trained in {train_time:.2f}s")
res = evaluate_model(rf, X_test, y_test, le, "RandomForest_200", train_time)
results.append(res)
joblib.dump(rf, MODEL_DIR / "classifier_rf_200_hybrid.pkl")
print(f"[OK] Model saved")

# Model 4: ExtraTreesClassifier (often better than RF)
print(f"\n{'='*70}")
print("Training: ExtraTreesClassifier")
print("="*70)
start = time.time()
et = ExtraTreesClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    n_jobs=-1,
    random_state=RANDOM_STATE
)
et.fit(X_train, y_train)
train_time = time.time() - start
print(f"[OK] ExtraTreesClassifier trained in {train_time:.2f}s")
res = evaluate_model(et, X_test, y_test, le, "ExtraTrees_200", train_time)
results.append(res)
joblib.dump(et, MODEL_DIR / "classifier_et_200_hybrid.pkl")
print(f"[OK] Model saved")

# Model 5: HistGradientBoosting (fast gradient boosting)
print(f"\n{'='*70}")
print("Training: HistGradientBoosting")
print("="*70)
start = time.time()
hgb = HistGradientBoostingClassifier(
    max_iter=200,
    learning_rate=0.1,
    max_depth=None,
    min_samples_leaf=20,
    l2_regularization=0.1,
    random_state=RANDOM_STATE
)
hgb.fit(X_train, y_train)
train_time = time.time() - start
print(f"[OK] HistGradientBoosting trained in {train_time:.2f}s")
res = evaluate_model(hgb, X_test, y_test, le, "HistGradientBoosting", train_time)
results.append(res)
joblib.dump(hgb, MODEL_DIR / "classifier_hgb_hybrid.pkl")
print(f"[OK] Model saved")

# Model 6: MLP (neural network)
print(f"\n{'='*70}")
print("Training: MLPClassifier")
print("="*70)
start = time.time()
mlp = MLPClassifier(
    hidden_layer_sizes=(512, 256, 128),
    activation='relu',
    solver='adam',
    alpha=0.0001,
    batch_size='auto',
    learning_rate='adaptive',
    learning_rate_init=0.001,
    max_iter=300,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=15,
    random_state=RANDOM_STATE
)
mlp.fit(X_train, y_train)
train_time = time.time() - start
print(f"[OK] MLPClassifier trained in {train_time:.2f}s")
res = evaluate_model(mlp, X_test, y_test, le, "MLP_512_256_128", train_time)
results.append(res)
joblib.dump(mlp, MODEL_DIR / "classifier_mlp_hybrid.pkl")
print(f"[OK] Model saved")

# ============================================================================
# Ensemble Methods
# ============================================================================

print("\n" + "="*70)
print("CREATING ENSEMBLE: Soft Voting")
print("="*70)

# Select best performing models for ensemble
# Use models that output probabilities well
start = time.time()
voting = VotingClassifier(
    estimators=[
        ('lr', LogisticRegression(C=10, solver='lbfgs', max_iter=2000, n_jobs=-1, random_state=RANDOM_STATE)),
        ('rf', RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)),
        ('et', ExtraTreesClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)),
        ('hgb', HistGradientBoostingClassifier(max_iter=200, random_state=RANDOM_STATE)),
    ],
    voting='soft',  # Soft voting uses predict_proba
    n_jobs=-1
)
voting.fit(X_train, y_train)
train_time = time.time() - start
print(f"[OK] VotingClassifier trained in {train_time:.2f}s")
res = evaluate_model(voting, X_test, y_test, le, "VotingClassifier_Soft", train_time)
results.append(res)
joblib.dump(voting, MODEL_DIR / "ensemble_voting_hybrid.pkl")
print(f"[OK] VotingClassifier saved")

# ============================================================================
# Stacking Ensemble
# ============================================================================

print("\n" + "="*70)
print("CREATING ENSEMBLE: Stacking")
print("="*70)

start = time.time()
stacking = StackingClassifier(
    estimators=[
        ('lr', LogisticRegression(C=10, solver='lbfgs', max_iter=2000, n_jobs=-1, random_state=RANDOM_STATE)),
        ('rf', RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=RANDOM_STATE)),
        ('et', ExtraTreesClassifier(n_estimators=150, n_jobs=-1, random_state=RANDOM_STATE)),
        ('hgb', HistGradientBoostingClassifier(max_iter=150, random_state=RANDOM_STATE)),
    ],
    final_estimator=LogisticRegression(C=5, max_iter=1000, random_state=RANDOM_STATE),
    cv=3,
    passthrough=False,  # Don't include original features
    n_jobs=-1
)
stacking.fit(X_train, y_train)
train_time = time.time() - start
print(f"[OK] StackingClassifier trained in {train_time:.2f}s")
res = evaluate_model(stacking, X_test, y_test, le, "StackingClassifier", train_time)
results.append(res)
joblib.dump(stacking, MODEL_DIR / "ensemble_stacking_hybrid.pkl")
print(f"[OK] StackingClassifier saved")

# ============================================================================
# Final Results
# ============================================================================

print("\n" + "="*70)
print("FINAL RESULTS COMPARISON")
print("="*70)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('accuracy', ascending=False)

print(f"\n{'Model':<30} {'Accuracy':<12} {'F1 Macro':<12} {'Train Time'}")
print("-"*70)
for _, row in results_df.iterrows():
    flag = " ***" if row['accuracy'] >= TARGET_ACCURACY else ""
    print(f"{row['model_name']:<30} {row['accuracy']:.4f}       {row['f1_macro']:.4f}       {row['train_time']:>8.2f}s{flag}")

# Best model
best = results_df.iloc[0]
print(f"\n{'='*70}")
print(f"BEST MODEL: {best['model_name']}")
print(f"Accuracy: {best['accuracy']:.2%}")
print(f"F1 Macro: {best['f1_macro']:.4f}")
print(f"Balanced Accuracy: {best['balanced_accuracy']:.4f}")

if best['accuracy'] >= TARGET_ACCURACY:
    print(f"\n[SUCCESS] Target accuracy {TARGET_ACCURACY:.1%} ACHIEVED!")
    print(f"[SUCCESS] Final model: {best['model_name']} with {best['accuracy']:.2%} accuracy")
else:
    print(f"\n[INFO] Target accuracy {TARGET_ACCURACY:.1%} not yet reached.")
    print(f"Current best: {best['accuracy']:.2%}")
    gap = TARGET_ACCURACY - best['accuracy']
    print(f"Gap to target: {gap:.2%}")
    print(f"\nNext steps:")
    print(f"  1. Try SMOTE for class imbalance")
    print(f"  2. Add TF-IDF features (computationally intensive)")
    print(f"  3. Try SVC with precomputed kernel (if time permits)")

# Save final results
results_df.to_csv(REPORTS_DIR / "hybrid_experiment_results.csv", index=False)
print(f"\n[OK] Results saved to: {REPORTS_DIR / 'hybrid_experiment_results.csv'}")

print("\n" + "="*70)
print("Hybrid Full Embeddings experiment complete!")
print("="*70)
