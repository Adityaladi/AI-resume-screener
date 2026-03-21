#!/usr/bin/env python3
"""
Ensemble Experiments for AI Resume Screener
============================================

Wave 4: Ensemble Methods to reach 85%+ accuracy target.

This script:
1. Loads hybrid features (embeddings + TF-IDF + structured)
2. Trains individual models with proven hyperparameters (literature-based)
3. Creates VotingClassifier with soft voting
4. Creates StackingClassifier with meta-learner
5. Evaluates all models and compares performance

Expected accuracy gain: +2-4% over single models → Target: 85%+

Author: AI Resume Screener Team
Date: 2025
"""

import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_validate
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

# Individual classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.naive_bayes import ComplementNB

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
CV_FOLDS = 5
TARGET_ACCURACY = 0.85

# Model paths
MODEL_DIR = Path("../models")
CACHE_DIR = MODEL_DIR / "cache"
REPORTS_DIR = Path("../reports")

# Data
DATA_PATH = Path("../data/resumes_final.csv")

# Embeddings
ST_MODEL_NAME = "all-mpnet-base-v2"
EMBEDDINGS_CACHE = CACHE_DIR / "embeddings_mpnet.npz"

# TF-IDF settings
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.95

# SVD settings
SVD_COMPONENTS = 300

# Ensure directories exist
MODEL_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

# MLflow optional
try:
    import mlflow
    mlflow.set_tracking_uri("file:../mlruns")
    mlflow.set_experiment("ai-resume-screener-ensemble")
    MLFLOW_AVAILABLE = True
    print("[OK] MLflow available")
except Exception as e:
    MLFLOW_AVAILABLE = False
    print(f"[WARNING] MLflow not available: {e}")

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

def evaluate_model(model, X_test, y_test, model_name, label_encoder):
    """Comprehensive model evaluation."""
    print(f"\n{'='*70}")
    print(f"Evaluating: {model_name}")
    print('='*70)
    
    # Predictions
    y_pred = model.predict(X_test)
    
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
        'report': report
    }

def cross_validate_model(model, X, y, model_name):
    """Cross-validation with multiple metrics."""
    print(f"\n[...] Cross-validating {model_name}...")
    
    scoring = {
        'accuracy': 'accuracy',
        'balanced_accuracy': 'balanced_accuracy',
        'f1_macro': 'f1_macro',
        'f1_weighted': 'f1_weighted',
        'precision_macro': 'precision_macro',
        'recall_macro': 'recall_macro'
    }
    
    cv_results = cross_validate(
        model,
        X,
        y,
        cv=CV_FOLDS,
        scoring=scoring,
        n_jobs=-1,
        verbose=0
    )
    
    print(f"[OK] {CV_FOLDS}-fold CV Results for {model_name}:")
    for metric, scores in cv_results.items():
        if metric.startswith('test_'):
            metric_name = metric.replace('test_', '')
            print(f"  {metric_name:20s}: {scores.mean():.4f} (+/- {scores.std():.4f})")
    
    return cv_results

# ============================================================================
# Main Pipeline
# ============================================================================

def main():
    print("\n" + "="*70)
    print("AI Resume Screener - Ensemble Experiments (Wave 4)")
    print("="*70)
    print(f"Target Accuracy: {TARGET_ACCURACY:.1%}")
    print(f"Random State: {RANDOM_STATE}")
    print(f"Test Size: {TEST_SIZE:.0%}")
    print(f"CV Folds: {CV_FOLDS}")
    
    # ========================================================================
    # 1. Load Data
    # ========================================================================
    print("\n[1/8] Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"[OK] Loaded {len(df)} resumes with {df['category'].nunique()} categories")
    
    # ========================================================================
    # 2. Generate/Load Embeddings
    # ========================================================================
    print("\n[2/8] Loading embeddings...")
    if EMBEDDINGS_CACHE.exists():
        embeddings = np.load(EMBEDDINGS_CACHE)['embeddings']
        print(f"[OK] Loaded cached embeddings: {embeddings.shape}")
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
    # 3. Generate TF-IDF Features + SVD
    # ========================================================================
    print("\n[3/8] Generating TF-IDF features...")
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        max_df=TFIDF_MAX_DF,
        sublinear_tf=True,
        strip_accents='unicode'
    )
    tfidf_features = vectorizer.fit_transform(df['resume_text'])
    print(f"[OK] TF-IDF features generated: {tfidf_features.shape}")
    
    # Apply SVD for dimensionality reduction
    print(f"[...] Applying TruncatedSVD (n_components={SVD_COMPONENTS})...")
    svd = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=RANDOM_STATE)
    tfidf_reduced = svd.fit_transform(tfidf_features)
    explained_variance = svd.explained_variance_ratio_.sum()
    print(f"[OK] SVD reduced: {tfidf_features.shape} --> {tfidf_reduced.shape}")
    print(f"[OK] Explained variance: {explained_variance:.2%}")
    
    # Save vectorizer and SVD
    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer_ensemble.pkl")
    joblib.dump(svd, MODEL_DIR / "svd_reducer_ensemble.pkl")
    print("[OK] TF-IDF vectorizer and SVD model saved")
    
    # ========================================================================
    # 4. Extract Structured Features
    # ========================================================================
    print("\n[4/8] Extracting structured features...")
    structured_features = []
    for text in df['resume_text']:
        features = extract_structured_features(text)
        structured_features.append(list(features.values()))
    
    structured_features = np.array(structured_features)
    print(f"[OK] Structured features extracted: {structured_features.shape}")
    
    # Normalize structured features
    scaler = StandardScaler()
    structured_scaled = scaler.fit_transform(structured_features)
    joblib.dump(scaler, MODEL_DIR / "feature_scaler_ensemble.pkl")
    print("[OK] Feature scaler saved")
    
    # ========================================================================
    # 5. Combine All Features
    # ========================================================================
    print("\n[5/8] Combining hybrid features...")
    combined_features = np.hstack([
        embeddings,          # (n, 768)
        tfidf_reduced,       # (n, 300)
        structured_scaled    # (n, 12)
    ])
    print(f"[OK] Combined features: {combined_features.shape}")
    print(f"    Embeddings:  {embeddings.shape[1]}")
    print(f"    TF-IDF:      {tfidf_reduced.shape[1]}")
    print(f"    Structured:  {structured_scaled.shape[1]}")
    
    # ========================================================================
    # 6. Encode Labels and Split Data
    # ========================================================================
    print("\n[6/8] Encoding labels and splitting data...")
    le = LabelEncoder()
    y_encoded = le.fit_transform(df['category'])
    joblib.dump(le, MODEL_DIR / "label_encoder_ensemble.pkl")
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
    # 7. Train Individual Models with Proven Hyperparameters
    # ========================================================================
    print("\n[7/8] Training individual models...")
    
    # Literature-proven hyperparameters
    models = {
        'LogisticRegression': LogisticRegression(
            C=1.0,
            solver='lbfgs',
            max_iter=1000,
            class_weight='balanced',
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        'SVC': SVC(
            C=1.0,
            kernel='rbf',
            gamma='scale',
            class_weight='balanced',
            probability=True,  # Required for soft voting
            random_state=RANDOM_STATE
        ),
        'RandomForest': RandomForestClassifier(
            n_estimators=200,
            max_depth=30,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        'ComplementNB': ComplementNB(
            alpha=0.5
        )
    }
    
    # Train and evaluate each model
    trained_models = {}
    results = {}
    
    for name, model in models.items():
        print(f"\n{'='*70}")
        print(f"Training: {name}")
        print('='*70)
        
        # Train
        print(f"[...] Fitting {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        print(f"[OK] {name} trained")
        
        # Cross-validation
        cv_results = cross_validate_model(model, X_train, y_train, name)
        
        # Test evaluation
        eval_results = evaluate_model(model, X_test, y_test, name, le)
        results[name] = eval_results
        
        # Save individual model
        model_path = MODEL_DIR / f"classifier_{name.lower()}_ensemble.pkl"
        joblib.dump(model, model_path)
        print(f"[OK] Model saved: {model_path}")
        
        # Log to MLflow
        if MLFLOW_AVAILABLE:
            try:
                with mlflow.start_run(run_name=name):
                    mlflow.log_params({
                        'model_type': name,
                        'embedding_model': ST_MODEL_NAME,
                        'feature_dims': combined_features.shape[1],
                        'tfidf_max_features': TFIDF_MAX_FEATURES,
                        'svd_components': SVD_COMPONENTS
                    })
                    mlflow.log_metrics({
                        'test_accuracy': eval_results['accuracy'],
                        'test_balanced_accuracy': eval_results['balanced_accuracy'],
                        'test_f1_macro': eval_results['f1_macro'],
                        'test_f1_weighted': eval_results['f1_weighted']
                    })
                    mlflow.sklearn.log_model(model, "model")
            except Exception as e:
                print(f"[WARNING] MLflow logging failed: {e}")
    
    # ========================================================================
    # 8. Create Ensemble Models
    # ========================================================================
    print("\n[8/8] Creating ensemble models...")
    
    # VotingClassifier (soft voting)
    print("\n" + "="*70)
    print("Training: VotingClassifier (soft voting)")
    print("="*70)
    
    voting_clf = VotingClassifier(
        estimators=[
            ('lr', trained_models['LogisticRegression']),
            ('svc', trained_models['SVC']),
            ('rf', trained_models['RandomForest'])
        ],
        voting='soft',
        n_jobs=-1
    )
    
    print("[...] Fitting VotingClassifier...")
    voting_clf.fit(X_train, y_train)
    print("[OK] VotingClassifier trained")
    
    # Evaluate
    voting_results = evaluate_model(voting_clf, X_test, y_test, "VotingClassifier", le)
    results['VotingClassifier'] = voting_results
    
    # Save
    voting_path = MODEL_DIR / "ensemble_voting.pkl"
    joblib.dump(voting_clf, voting_path)
    print(f"[OK] VotingClassifier saved: {voting_path}")
    
    # StackingClassifier
    print("\n" + "="*70)
    print("Training: StackingClassifier")
    print("="*70)
    
    stacking_clf = StackingClassifier(
        estimators=[
            ('lr', trained_models['LogisticRegression']),
            ('rf', trained_models['RandomForest']),
            ('nb', trained_models['ComplementNB'])
        ],
        final_estimator=LogisticRegression(
            C=1.0,
            solver='lbfgs',
            max_iter=1000,
            random_state=RANDOM_STATE
        ),
        cv=5,
        n_jobs=-1
    )
    
    print("[...] Fitting StackingClassifier...")
    stacking_clf.fit(X_train, y_train)
    print("[OK] StackingClassifier trained")
    
    # Evaluate
    stacking_results = evaluate_model(stacking_clf, X_test, y_test, "StackingClassifier", le)
    results['StackingClassifier'] = stacking_results
    
    # Save
    stacking_path = MODEL_DIR / "ensemble_stacking.pkl"
    joblib.dump(stacking_clf, stacking_path)
    print(f"[OK] StackingClassifier saved: {stacking_path}")
    
    # ========================================================================
    # Final Comparison
    # ========================================================================
    print("\n" + "="*70)
    print("FINAL RESULTS COMPARISON")
    print("="*70)
    print(f"\n{'Model':<25} {'Accuracy':<12} {'Balanced Acc':<14} {'F1 Macro':<12} {'F1 Weighted'}")
    print("-" * 70)
    
    # Sort by accuracy
    sorted_results = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    
    for model_name, metrics in sorted_results:
        acc = metrics['accuracy']
        bal_acc = metrics['balanced_accuracy']
        f1_macro = metrics['f1_macro']
        f1_weighted = metrics['f1_weighted']
        
        status = "[TARGET MET]" if acc >= TARGET_ACCURACY else ""
        print(f"{model_name:<25} {acc:<12.4f} {bal_acc:<14.4f} {f1_macro:<12.4f} {f1_weighted:<12.4f} {status}")
    
    # Best model
    best_model_name, best_metrics = sorted_results[0]
    best_accuracy = best_metrics['accuracy']
    
    print("\n" + "="*70)
    print(f"BEST MODEL: {best_model_name}")
    print(f"Accuracy: {best_accuracy:.4f}")
    
    if best_accuracy >= TARGET_ACCURACY:
        print(f"\n[SUCCESS] Target accuracy {TARGET_ACCURACY:.1%} achieved!")
        print(f"Best model: {best_model_name} with {best_accuracy:.2%} accuracy")
        
        # Save as final model
        if best_model_name == 'VotingClassifier':
            final_model = voting_clf
        elif best_model_name == 'StackingClassifier':
            final_model = stacking_clf
        else:
            final_model = trained_models[best_model_name]
        
        final_path = MODEL_DIR / "classifier_final.pkl"
        joblib.dump(final_model, final_path)
        print(f"[OK] Final model saved: {final_path}")
    else:
        print(f"\n[INFO] Target accuracy {TARGET_ACCURACY:.1%} not yet reached.")
        print(f"Current best: {best_accuracy:.2%}")
        print("Recommendation: Proceed to Wave 5 (SMOTE) for further improvement.")
    
    print("\n" + "="*70)
    print("Ensemble experiments complete!")
    print("="*70)

if __name__ == "__main__":
    main()
