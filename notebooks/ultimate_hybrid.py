#!/usr/bin/env python3
"""
Ultimate Hybrid Model - Target 85%+ Accuracy
============================================

This script combines ALL available signals:
1. Full embeddings (768 dims) - semantic understanding
2. TF-IDF with SVD (300 dims) - lexical patterns
3. Structured features (12 dims) - domain signals
4. SMOTE for class imbalance handling

Total features: 768 + 300 + 12 = 1080 dims

Progress so far:
- Baseline (embeddings only): 79.54%
- + Structured features: 81.68%
- + TF-IDF + SMOTE: Target 85%+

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

# Suppress matplotlib backend warnings
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    f1_score
)

# SMOTE for class imbalance
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from feature_engineering import extract_structured_features

warnings.filterwarnings('ignore')

# ============================================================================
# Configuration
# ============================================================================

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_ACCURACY = 0.85

# Feature dimensions
TFIDF_MAX_FEATURES = 10000
TFIDF_SVD_COMPONENTS = 300  # Reduce TF-IDF from 10K to 300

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
print("Ultimate Hybrid Model - Target 85%+ Accuracy")
print("="*70)
print(f"Target: {TARGET_ACCURACY:.1%}")
print(f"Features: Embeddings(768) + TF-IDF/SVD({TFIDF_SVD_COMPONENTS}) + Structured(12)")
print(f"Class balancing: SMOTE")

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
    print(f"\n--- {model_name} Results ---")
    
    start = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start
    
    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Accuracy:          {acc:.4f}")
    print(f"Balanced Accuracy: {bal_acc:.4f}")
    print(f"F1 (macro):        {f1_macro:.4f}")
    print(f"F1 (weighted):     {f1_weighted:.4f}")
    print(f"Train time:        {train_time:.2f}s")
    
    # Save classification report
    report = classification_report(y_test, y_pred, 
                                   target_names=label_encoder.classes_,
                                   output_dict=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = REPORTS_DIR / f"classification_report_{model_name}_{timestamp}.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"[OK] Report saved: {report_path}")
    
    # Save confusion matrix
    cm_path = MODEL_DIR / f"confusion_matrix_{model_name}_{timestamp}.png"
    save_confusion_matrix(y_test, y_pred, label_encoder, model_name, cm_path)
    
    return {
        'model_name': model_name,
        'accuracy': acc,
        'balanced_accuracy': bal_acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'train_time': train_time,
    }


# ============================================================================
# Main Pipeline
# ============================================================================

total_start = time.time()

# 1. Load data
print(f"\n[1/8] Loading data...")
df = pd.read_csv(DATA_PATH)
texts = df['resume_text'].tolist()
labels = df['category'].tolist()
print(f"[OK] Loaded {len(texts)} resumes with {len(set(labels))} categories")

# Check class distribution
from collections import Counter
class_dist = Counter(labels)
print(f"Class distribution:")
for cat, count in sorted(class_dist.items(), key=lambda x: -x[1])[:5]:
    print(f"  {cat}: {count} ({count/len(labels)*100:.1f}%)")
print(f"  ... and {len(class_dist)-5} more categories")

# 2. Load embeddings
print(f"\n[2/8] Loading embeddings...")
cached = np.load(EMBEDDINGS_CACHE)
embeddings = cached['embeddings']
print(f"[OK] Embeddings: {embeddings.shape}")

# 3. Create TF-IDF features with SVD
print(f"\n[3/8] Creating TF-IDF features with SVD ({TFIDF_MAX_FEATURES} -> {TFIDF_SVD_COMPONENTS})...")
tfidf_start = time.time()

tfidf = TfidfVectorizer(
    max_features=TFIDF_MAX_FEATURES,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)
tfidf_matrix = tfidf.fit_transform(texts)
print(f"[OK] TF-IDF matrix: {tfidf_matrix.shape}")

svd = TruncatedSVD(n_components=TFIDF_SVD_COMPONENTS, random_state=RANDOM_STATE)
tfidf_svd = svd.fit_transform(tfidf_matrix)
print(f"[OK] SVD reduced: {tfidf_svd.shape}")
print(f"[OK] Explained variance: {svd.explained_variance_ratio_.sum()*100:.1f}%")

# Save TF-IDF pipeline
joblib.dump(tfidf, MODEL_DIR / "tfidf_vectorizer_ultimate.pkl")
joblib.dump(svd, MODEL_DIR / "tfidf_svd_ultimate.pkl")
print(f"[OK] TF-IDF pipeline saved ({time.time()-tfidf_start:.1f}s)")

# 4. Extract structured features
print(f"\n[4/8] Extracting structured features...")
struct_start = time.time()
structured_features = np.array([
    list(extract_structured_features(text).values()) 
    for text in texts
])
print(f"[OK] Structured features: {structured_features.shape}")
print(f"[OK] Extraction time: {time.time()-struct_start:.1f}s")

# 5. Scale features
print(f"\n[5/8] Scaling features...")
scaler_tfidf = StandardScaler()
tfidf_scaled = scaler_tfidf.fit_transform(tfidf_svd)

scaler_struct = StandardScaler()
struct_scaled = scaler_struct.fit_transform(structured_features)

joblib.dump(scaler_tfidf, MODEL_DIR / "scaler_tfidf_ultimate.pkl")
joblib.dump(scaler_struct, MODEL_DIR / "scaler_struct_ultimate.pkl")
print(f"[OK] Scalers saved")

# 6. Combine all features
print(f"\n[6/8] Combining features...")
X = np.hstack([embeddings, tfidf_scaled, struct_scaled])
print(f"[OK] Combined features: {X.shape}")
print(f"    Embeddings: {embeddings.shape[1]}")
print(f"    TF-IDF/SVD: {tfidf_scaled.shape[1]}")
print(f"    Structured: {struct_scaled.shape[1]}")

# 7. Encode labels and split
print(f"\n[7/8] Encoding labels and splitting data...")
le = LabelEncoder()
y = le.fit_transform(labels)
joblib.dump(le, MODEL_DIR / "label_encoder_ultimate.pkl")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"[OK] Label encoder saved ({len(le.classes_)} classes)")
print(f"[OK] Train: {len(X_train)} samples, Test: {len(X_test)} samples")

# 8. Apply SMOTE to training data
print(f"\n[8/8] Applying SMOTE for class balancing...")
smote_start = time.time()
smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=3)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print(f"[OK] SMOTE applied: {X_train.shape[0]} -> {X_train_smote.shape[0]} samples")
print(f"[OK] SMOTE time: {time.time()-smote_start:.1f}s")

# ============================================================================
# Model Training
# ============================================================================

print("\n" + "="*70)
print("TRAINING MODELS")
print("="*70)

results = []

# Model 1: LogisticRegression (proven best single model)
print(f"\n{'='*70}")
print("Training: LogisticRegression (C=10, SMOTE)")
print("="*70)
start = time.time()
lr = LogisticRegression(
    C=10.0,
    solver='lbfgs',
    max_iter=2000,
    n_jobs=-1,
    random_state=RANDOM_STATE
)
lr.fit(X_train_smote, y_train_smote)
train_time = time.time() - start
res = evaluate_model(lr, X_test, y_test, le, "LR_C10_SMOTE_Ultimate", train_time)
results.append(res)
joblib.dump(lr, MODEL_DIR / "classifier_lr_ultimate.pkl")

# Model 2: LogisticRegression without SMOTE (comparison)
print(f"\n{'='*70}")
print("Training: LogisticRegression (C=10, no SMOTE)")
print("="*70)
start = time.time()
lr_no_smote = LogisticRegression(
    C=10.0,
    solver='lbfgs',
    max_iter=2000,
    n_jobs=-1,
    random_state=RANDOM_STATE
)
lr_no_smote.fit(X_train, y_train)
train_time = time.time() - start
res = evaluate_model(lr_no_smote, X_test, y_test, le, "LR_C10_NoSMOTE", train_time)
results.append(res)

# Model 3: ExtraTrees (fast and effective)
print(f"\n{'='*70}")
print("Training: ExtraTreesClassifier (SMOTE)")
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
et.fit(X_train_smote, y_train_smote)
train_time = time.time() - start
res = evaluate_model(et, X_test, y_test, le, "ExtraTrees_SMOTE", train_time)
results.append(res)
joblib.dump(et, MODEL_DIR / "classifier_et_ultimate.pkl")

# Model 4: HistGradientBoosting (fast gradient boosting)
print(f"\n{'='*70}")
print("Training: HistGradientBoosting (SMOTE)")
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
hgb.fit(X_train_smote, y_train_smote)
train_time = time.time() - start
res = evaluate_model(hgb, X_test, y_test, le, "HistGB_SMOTE", train_time)
results.append(res)
joblib.dump(hgb, MODEL_DIR / "classifier_hgb_ultimate.pkl")

# ============================================================================
# Ensemble Methods
# ============================================================================

print("\n" + "="*70)
print("CREATING ENSEMBLE: Soft Voting")
print("="*70)

start = time.time()
voting = VotingClassifier(
    estimators=[
        ('lr', LogisticRegression(C=10, solver='lbfgs', max_iter=2000, n_jobs=-1, random_state=RANDOM_STATE)),
        ('et', ExtraTreesClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)),
        ('hgb', HistGradientBoostingClassifier(max_iter=200, random_state=RANDOM_STATE)),
    ],
    voting='soft',
    n_jobs=-1
)
voting.fit(X_train_smote, y_train_smote)
train_time = time.time() - start
res = evaluate_model(voting, X_test, y_test, le, "VotingEnsemble_SMOTE", train_time)
results.append(res)
joblib.dump(voting, MODEL_DIR / "ensemble_voting_ultimate.pkl")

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

total_time = time.time() - total_start
print(f"\nTotal pipeline time: {total_time:.1f}s ({total_time/60:.1f} min)")

if best['accuracy'] >= TARGET_ACCURACY:
    print(f"\n{'*'*70}")
    print(f"[SUCCESS] TARGET ACCURACY {TARGET_ACCURACY:.1%} ACHIEVED!")
    print(f"[SUCCESS] Final model: {best['model_name']} with {best['accuracy']:.2%} accuracy")
    print(f"{'*'*70}")
else:
    gap = TARGET_ACCURACY - best['accuracy']
    print(f"\n[INFO] Target accuracy {TARGET_ACCURACY:.1%} not yet reached.")
    print(f"Current best: {best['accuracy']:.2%}")
    print(f"Gap to target: {gap:.2%}")
    print(f"\nProgress summary:")
    print(f"  Baseline:           79.54%")
    print(f"  + Structured:       81.68%")
    print(f"  + TF-IDF + SMOTE:   {best['accuracy']:.2%}")
    print(f"\nNext steps to consider:")
    print(f"  1. Hyperparameter tuning (RandomizedSearchCV)")
    print(f"  2. More sophisticated ensemble (stacking)")
    print(f"  3. Category taxonomy refinement")
    print(f"  4. Additional feature engineering")

# Save final results
results_df.to_csv(REPORTS_DIR / "ultimate_experiment_results.csv", index=False)
print(f"\n[OK] Results saved to: {REPORTS_DIR / 'ultimate_experiment_results.csv'}")

print("\n" + "="*70)
print("Ultimate Hybrid Model experiment complete!")
print("="*70)
