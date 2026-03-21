#!/usr/bin/env python3
"""
Fast Ensemble Experiments - Aggressive Optimizations
=====================================================

This is a computationally-optimized version that:
1. Uses ONLY embeddings (no TF-IDF to avoid timeout)
2. Reduces SVD on embeddings from 768 to 200 dims
3. Uses faster models (no SVC due to O(n^2) complexity)
4. Trains on stratified sample if dataset too large

Goal: Reach 85%+ accuracy with manageable training time (<5 min).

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
from sklearn.decomposition import TruncatedSVD

# Fast classifiers only
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier,
    HistGradientBoostingClassifier
)

# Metrics
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    f1_score
)

# For embeddings
from sentence_transformers import SentenceTransformer

# Feature engineering
from feature_engineering import extract_structured_features

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# Configuration
# ============================================================================

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 3  # Reduced from 5
TARGET_ACCURACY = 0.85

# Optimization flags
USE_SAMPLE = False  # Set to True if still timing out
SAMPLE_SIZE = 5000  # Stratified sample size
EMBEDDING_SVD = 200  # Reduce embeddings from 768 to 200

# Model paths
MODEL_DIR = Path("../models")
CACHE_DIR = MODEL_DIR / "cache"
REPORTS_DIR = Path("../reports")

# Data
DATA_PATH = Path("../data/resumes_final.csv")

# Embeddings
ST_MODEL_NAME = "all-mpnet-base-v2"
EMBEDDINGS_CACHE = CACHE_DIR / "embeddings_mpnet.npz"

# Ensure directories exist
MODEL_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

print("\n" + "="*70)
print("Fast Ensemble Experiments - Aggressive Optimizations")
print("="*70)
print(f"Target Accuracy: {TARGET_ACCURACY:.1%}")
print(f"Embedding SVD: {EMBEDDING_SVD} components")
print(f"CV Folds: {CV_FOLDS}")
print(f"Use Sample: {USE_SAMPLE}")

# ============================================================================
# Helper Functions
# ============================================================================

def save_confusion_matrix(y_true, y_pred, label_encoder, model_name, output_path):
    """Save confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_,
        cbar_kws={'label': 'Count'}
    )
    plt.title(f'Confusion Matrix - {model_name}', fontsize=16, pad=20)
    plt.xlabel('Predicted Category', fontsize=12)
    plt.ylabel('True Category', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[OK] Confusion matrix saved: {output_path}")

def evaluate_model(model, X_test, y_test, model_name, label_encoder, train_time):
    """Comprehensive model evaluation."""
    print(f"\n{'='*70}")
    print(f"Evaluating: {model_name}")
    print('='*70)
    
    # Predictions
    start_time = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_time
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    
    print(f"\nTest Metrics:")
    print(f"  Accuracy:          {accuracy:.4f}")
    print(f"  Balanced Accuracy: {balanced_acc:.4f}")
    print(f"  F1 (macro):        {f1_macro:.4f}")
    print(f"  F1 (weighted):     {f1_weighted:.4f}")
    print(f"\nTiming:")
    print(f"  Train time:        {train_time:.2f}s")
    print(f"  Prediction time:   {pred_time:.2f}s")
    
    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0
    )
    
    # Save report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = REPORTS_DIR / f"classification_report_{model_name}_{timestamp}.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"[OK] Classification report saved: {report_path}")
    
    # Confusion matrix
    cm_path = MODEL_DIR / f"confusion_matrix_{model_name}_{timestamp}.png"
    save_confusion_matrix(y_test, y_pred, label_encoder, model_name, cm_path)
    
    return {
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'train_time': train_time,
        'pred_time': pred_time,
        'report': report
    }

# ============================================================================
# Main Pipeline
# ============================================================================

def main():
    start_total = time.time()
    
    # ========================================================================
    # 1. Load Data
    # ========================================================================
    print("\n[1/6] Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"[OK] Loaded {len(df)} resumes with {df['category'].nunique()} categories")
    
    # Optional: Use stratified sample
    if USE_SAMPLE and len(df) > SAMPLE_SIZE:
        print(f"[...] Using stratified sample of {SAMPLE_SIZE} resumes...")
        df = df.groupby('category', group_keys=False).apply(
            lambda x: x.sample(min(len(x), SAMPLE_SIZE // df['category'].nunique()), random_state=RANDOM_STATE)
        )
        print(f"[OK] Sample size: {len(df)} resumes")
    
    # ========================================================================
    # 2. Load Embeddings
    # ========================================================================
    print("\n[2/6] Loading embeddings...")
    if EMBEDDINGS_CACHE.exists():
        all_embeddings = np.load(EMBEDDINGS_CACHE)['embeddings']
        print(f"[OK] Loaded cached embeddings: {all_embeddings.shape}")
        
        # Filter to match sampled data if needed
        if USE_SAMPLE:
            embeddings = all_embeddings[df.index]
            print(f"[OK] Filtered to sample: {embeddings.shape}")
        else:
            embeddings = all_embeddings
    else:
        print(f"[...] Generating embeddings with {ST_MODEL_NAME}...")
        model_st = SentenceTransformer(ST_MODEL_NAME)
        embeddings = model_st.encode(
            df['resume_text'].tolist(),
            show_progress_bar=True,
            batch_size=32
        )
        np.savez_compressed(EMBEDDINGS_CACHE, embeddings=embeddings)
        print(f"[OK] Embeddings cached: {embeddings.shape}")
    
    # ========================================================================
    # 3. Apply SVD to Embeddings
    # ========================================================================
    print(f"\n[3/6] Applying SVD to embeddings (n_components={EMBEDDING_SVD})...")
    svd = TruncatedSVD(n_components=EMBEDDING_SVD, random_state=RANDOM_STATE)
    embeddings_reduced = svd.fit_transform(embeddings)
    explained_variance = svd.explained_variance_ratio_.sum()
    print(f"[OK] SVD reduced: {embeddings.shape} --> {embeddings_reduced.shape}")
    print(f"[OK] Explained variance: {explained_variance:.2%}")
    
    joblib.dump(svd, MODEL_DIR / "embedding_svd_fast.pkl")
    print("[OK] Embedding SVD model saved")
    
    # ========================================================================
    # 4. Extract Structured Features
    # ========================================================================
    print("\n[4/6] Extracting structured features...")
    structured_features = []
    for text in df['resume_text']:
        features = extract_structured_features(text)
        structured_features.append(list(features.values()))
    
    structured_features = np.array(structured_features)
    print(f"[OK] Structured features extracted: {structured_features.shape}")
    
    # Normalize
    scaler = StandardScaler()
    structured_scaled = scaler.fit_transform(structured_features)
    joblib.dump(scaler, MODEL_DIR / "feature_scaler_fast.pkl")
    print("[OK] Feature scaler saved")
    
    # ========================================================================
    # 5. Combine Features
    # ========================================================================
    print("\n[5/6] Combining features...")
    combined_features = np.hstack([
        embeddings_reduced,   # (n, 200)
        structured_scaled     # (n, 12)
    ])
    print(f"[OK] Combined features: {combined_features.shape}")
    print(f"    Embeddings (SVD): {embeddings_reduced.shape[1]}")
    print(f"    Structured:       {structured_scaled.shape[1]}")
    
    # ========================================================================
    # 6. Encode Labels and Split
    # ========================================================================
    print("\n[6/6] Encoding labels and splitting data...")
    le = LabelEncoder()
    y_encoded = le.fit_transform(df['category'])
    joblib.dump(le, MODEL_DIR / "label_encoder_fast.pkl")
    print(f"[OK] Label encoder saved ({len(le.classes_)} classes)")
    
    X_train, X_test, y_train, y_test = train_test_split(
        combined_features,
        y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_encoded
    )
    print(f"[OK] Train: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples")
    
    # ========================================================================
    # Train Fast Models
    # ========================================================================
    print("\n" + "="*70)
    print("TRAINING FAST MODELS")
    print("="*70)
    
    # Fast models only (no SVC)
    models = {
        'LogisticRegression': LogisticRegression(
            C=1.0,
            solver='lbfgs',
            max_iter=1000,
            class_weight='balanced',
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        'RidgeClassifier': RidgeClassifier(
            alpha=1.0,
            class_weight='balanced',
            random_state=RANDOM_STATE
        ),
        'RandomForest': RandomForestClassifier(
            n_estimators=100,  # Reduced from 200
            max_depth=20,      # Reduced from 30
            min_samples_split=10,
            class_weight='balanced',
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        'HistGradientBoosting': HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.1,
            max_depth=10,
            random_state=RANDOM_STATE
        )
    }
    
    trained_models = {}
    results = {}
    
    for name, model in models.items():
        print(f"\n{'='*70}")
        print(f"Training: {name}")
        print('='*70)
        
        # Train
        start_time = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_time
        trained_models[name] = model
        print(f"[OK] {name} trained in {train_time:.2f}s")
        
        # Evaluate
        eval_results = evaluate_model(model, X_test, y_test, name, le, train_time)
        results[name] = eval_results
        
        # Save
        model_path = MODEL_DIR / f"classifier_{name.lower()}_fast.pkl"
        joblib.dump(model, model_path)
        print(f"[OK] Model saved: {model_path}")
    
    # ========================================================================
    # Create Ensemble
    # ========================================================================
    print("\n" + "="*70)
    print("CREATING ENSEMBLE: VotingClassifier")
    print("="*70)
    
    voting_clf = VotingClassifier(
        estimators=[
            ('lr', trained_models['LogisticRegression']),
            ('ridge', trained_models['RidgeClassifier']),
            ('rf', trained_models['RandomForest']),
            ('hgb', trained_models['HistGradientBoosting'])
        ],
        voting='hard',  # Hard voting (faster than soft)
        n_jobs=-1
    )
    
    start_time = time.time()
    voting_clf.fit(X_train, y_train)
    train_time = time.time() - start_time
    print(f"[OK] VotingClassifier trained in {train_time:.2f}s")
    
    # Evaluate
    voting_results = evaluate_model(voting_clf, X_test, y_test, "VotingClassifier", le, train_time)
    results['VotingClassifier'] = voting_results
    
    # Save
    voting_path = MODEL_DIR / "ensemble_voting_fast.pkl"
    joblib.dump(voting_clf, voting_path)
    print(f"[OK] VotingClassifier saved: {voting_path}")
    
    # ========================================================================
    # Final Comparison
    # ========================================================================
    total_time = time.time() - start_total
    
    print("\n" + "="*70)
    print("FINAL RESULTS COMPARISON")
    print("="*70)
    print(f"\n{'Model':<25} {'Accuracy':<12} {'F1 Macro':<12} {'Train Time'}")
    print("-" * 70)
    
    sorted_results = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    
    for model_name, metrics in sorted_results:
        acc = metrics['accuracy']
        f1 = metrics['f1_macro']
        t_time = metrics['train_time']
        
        status = "[TARGET MET]" if acc >= TARGET_ACCURACY else ""
        print(f"{model_name:<25} {acc:<12.4f} {f1:<12.4f} {t_time:>8.2f}s  {status}")
    
    best_model_name, best_metrics = sorted_results[0]
    best_accuracy = best_metrics['accuracy']
    
    print("\n" + "="*70)
    print(f"BEST MODEL: {best_model_name}")
    print(f"Accuracy: {best_accuracy:.4f}")
    print(f"Total pipeline time: {total_time:.2f}s")
    
    if best_accuracy >= TARGET_ACCURACY:
        print(f"\n[SUCCESS] Target accuracy {TARGET_ACCURACY:.1%} achieved!")
        
        # Save as final model
        if best_model_name == 'VotingClassifier':
            final_model = voting_clf
        else:
            final_model = trained_models[best_model_name]
        
        final_path = MODEL_DIR / "classifier_final.pkl"
        joblib.dump(final_model, final_path)
        print(f"[OK] Final model saved: {final_path}")
    else:
        print(f"\n[INFO] Target accuracy {TARGET_ACCURACY:.1%} not yet reached.")
        print(f"Current best: {best_accuracy:.2%}")
        print("Next steps:")
        print("  1. Try USE_SAMPLE=False for full dataset")
        print("  2. Proceed to Wave 5 (SMOTE)")
        print("  3. Add TF-IDF features back if computationally feasible")
    
    print("\n" + "="*70)
    print("Fast ensemble experiments complete!")
    print("="*70)

if __name__ == "__main__":
    main()
