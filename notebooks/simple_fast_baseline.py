#!/usr/bin/env python3
"""
Simple Fast Baseline - No SVD, Fast Models Only
================================================

Test if embeddings alone (no SVD) with fast models can match baseline 75-80%.

Strategy:
1. Use raw normalized embeddings (768-dim) - NO SVD
2. Use only O(n) models: LogisticRegression, Ridge
3. Skip SVC entirely (too slow)

If this gets 75-80%, we confirm SVD was the problem.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report

# Paths
DATA_PATH = Path("../data/resumes_final.csv")
EMBEDDINGS_CACHE = Path("../models/cache/embeddings_mpnet.npz")
MODEL_DIR = Path("../models")

RANDOM_STATE = 42
TEST_SIZE = 0.2

print("="*70)
print("Simple Fast Baseline - Raw Embeddings + Fast Models")
print("="*70)

# Load data
print("\n[1/4] Loading data...")
df = pd.read_csv(DATA_PATH)
print(f"[OK] Loaded {len(df)} resumes, {df['category'].nunique()} categories")

# Load or generate embeddings (normalized, 768-dim)
print("\n[2/4] Loading/generating normalized embeddings...")
if EMBEDDINGS_CACHE.exists():
    embeddings = np.load(EMBEDDINGS_CACHE)['embeddings']
    print(f"[OK] Loaded cached embeddings: {embeddings.shape}")
else:
    print(f"[...] Cache not found. Generating embeddings with all-mpnet-base-v2...")
    print("   This will take ~10 minutes on CPU...")
    from sentence_transformers import SentenceTransformer
    model_st = SentenceTransformer("all-mpnet-base-v2")
    embeddings = model_st.encode(
        df['resume_text'].tolist(),
        show_progress_bar=True,
        batch_size=32,
        normalize_embeddings=True
    )
    # Save to cache
    EMBEDDINGS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EMBEDDINGS_CACHE, embeddings=embeddings, n_texts=len(df))
    print(f"[OK] Embeddings cached: {embeddings.shape}")

print(f"[OK] Normalized: {np.linalg.norm(embeddings[0]):.4f}")

# Encode labels
print("\n[3/4] Encoding labels...")
le = LabelEncoder()
y = le.fit_transform(df['category'])
joblib.dump(le, MODEL_DIR / "label_encoder_simple.pkl")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    embeddings, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)
print(f"[OK] Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# Train fast models
print("\n[4/4] Training fast models...")
results = {}

# LogisticRegression with different regularization
for C in [0.1, 1.0, 5.0, 10.0]:
    model_name = f"LogisticRegression_C{C}"
    print(f"\n--- {model_name} ---")
    
    start = time.time()
    model = LogisticRegression(
        C=C,
        max_iter=1000,
        solver='lbfgs',
        class_weight='balanced',
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    train_time = time.time() - start
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Train time:        {train_time:.2f}s")
    print(f"Accuracy:          {acc:.4f}")
    print(f"Balanced Accuracy: {bal_acc:.4f}")
    print(f"F1 (macro):        {f1_macro:.4f}")
    print(f"F1 (weighted):     {f1_weighted:.4f}")
    
    results[model_name] = {
        'accuracy': acc,
        'balanced_accuracy': bal_acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'train_time': train_time
    }
    
    # Save best C=5 model (original baseline)
    if C == 5.0:
        joblib.dump(model, MODEL_DIR / "classifier_lr_simple.pkl")
        print(f"[OK] Model saved (C=5 baseline)")

# RidgeClassifier
print(f"\n--- RidgeClassifier ---")
start = time.time()
ridge = RidgeClassifier(
    alpha=1.0,
    class_weight='balanced',
    random_state=RANDOM_STATE
)
ridge.fit(X_train, y_train)
train_time = time.time() - start

y_pred = ridge.predict(X_test)
acc = accuracy_score(y_test, y_pred)
bal_acc = balanced_accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average='macro')
f1_weighted = f1_score(y_test, y_pred, average='weighted')

print(f"Train time:        {train_time:.2f}s")
print(f"Accuracy:          {acc:.4f}")
print(f"Balanced Accuracy: {bal_acc:.4f}")
print(f"F1 (macro):        {f1_macro:.4f}")
print(f"F1 (weighted):     {f1_weighted:.4f}")

results['RidgeClassifier'] = {
    'accuracy': acc,
    'balanced_accuracy': bal_acc,
    'f1_macro': f1_macro,
    'f1_weighted': f1_weighted,
    'train_time': train_time
}

# Final comparison
print("\n" + "="*70)
print("FINAL RESULTS")
print("="*70)
print(f"\n{'Model':<30} {'Accuracy':<12} {'F1 Macro':<12} {'Train Time'}")
print("-" * 70)

sorted_results = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
for model_name, metrics in sorted_results:
    print(f"{model_name:<30} {metrics['accuracy']:<12.4f} {metrics['f1_macro']:<12.4f} {metrics['train_time']:>8.2f}s")

best_model, best_metrics = sorted_results[0]
best_acc = best_metrics['accuracy']

print("\n" + "="*70)
print(f"BEST MODEL: {best_model}")
print(f"Accuracy: {best_acc:.2%}")
print()

if best_acc >= 0.75:
    print("[SUCCESS] Baseline reproduced!")
    print("Raw embeddings + LogisticRegression achieves 75-80% as expected.")
    print("\nNext: Add TF-IDF and structured features WITHOUT SVD on embeddings.")
else:
    print(f"[WARNING] Expected 75-80%, got {best_acc:.2%}")
    print("Something may be wrong with the data or embeddings.")

print("="*70)
