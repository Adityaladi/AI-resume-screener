#!/usr/bin/env python3
"""
Baseline Test - Replicate Original Training Exactly
===================================================

This script replicates the EXACT baseline training from model_training.py
to verify that embeddings + simple classifier still achieves 75-80% accuracy.

If this works, we know the feature engineering is the problem.
If this fails, embeddings cache might be corrupted.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

# Paths
DATA_PATH = Path("../data/resumes_final.csv")
EMBEDDINGS_CACHE = Path("../models/cache/embeddings_mpnet.npz")

RANDOM_STATE = 42
TEST_SIZE = 0.2

print("="*70)
print("BASELINE TEST - Replicate Original Training")
print("="*70)

# Load data
print("\n[1/3] Loading data...")
df = pd.read_csv(DATA_PATH)
print(f"[OK] Loaded {len(df)} resumes, {df['category'].nunique()} categories")

# Load embeddings (should be normalized)
print("\n[2/3] Loading normalized embeddings...")
embeddings = np.load(EMBEDDINGS_CACHE)['embeddings']
print(f"[OK] Embeddings shape: {embeddings.shape}")
print(f"[OK] First embedding norm: {np.linalg.norm(embeddings[0]):.4f} (should be 1.0)")

# Encode labels
le = LabelEncoder()
y = le.fit_transform(df['category'])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    embeddings, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)
print(f"[OK] Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# Train models
print("\n[3/3] Training baseline models...")

# LogisticRegression (original params)
print("\n--- LogisticRegression ---")
lr = LogisticRegression(C=5, max_iter=1000, random_state=RANDOM_STATE, n_jobs=-1)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
acc_lr = accuracy_score(y_test, y_pred_lr)
f1_lr = f1_score(y_test, y_pred_lr, average='weighted')
print(f"Accuracy:  {acc_lr:.4f}")
print(f"F1 Score:  {f1_lr:.4f}")

# SVC (original params)
print("\n--- SVC ---")
svc = SVC(C=10, kernel='rbf', random_state=RANDOM_STATE)
svc.fit(X_train, y_train)
y_pred_svc = svc.predict(X_test)
acc_svc = accuracy_score(y_test, y_pred_svc)
f1_svc = f1_score(y_test, y_pred_svc, average='weighted')
print(f"Accuracy:  {acc_svc:.4f}")
print(f"F1 Score:  {f1_svc:.4f}")

print("\n" + "="*70)
print("BASELINE RESULTS")
print("="*70)
print(f"LogisticRegression: {acc_lr:.2%}")
print(f"SVC:                {acc_svc:.2%}")
print()

if acc_svc >= 0.75:
    print("[SUCCESS] Baseline reproduced! Original embeddings are good.")
    print("Issue is with feature engineering pipeline.")
else:
    print("[FAIL] Cannot reproduce baseline. Embeddings might be corrupted.")
