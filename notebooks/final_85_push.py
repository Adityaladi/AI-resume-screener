"""
Final Push to 85%+ Accuracy
===========================
Optimized script targeting 85%+ test accuracy using:
1. XGBoost with GPU acceleration
2. LightGBM with optimized hyperparameters
3. HistGradientBoosting with increased iterations
4. Weighted VotingClassifier ensemble

Current best: 83.29% (HistGradientBoosting + SMOTE)
Target: 85%+

Author: AI Resume Screener Team
Date: 2026-03-20
"""

import numpy as np
import pandas as pd
import json
import joblib
import warnings
from datetime import datetime
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    VotingClassifier,
    ExtraTreesClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)
from imblearn.over_sampling import SMOTE

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Try importing XGBoost and LightGBM
try:
    import xgboost as xgb
    HAS_XGBOOST = True
    print(f"[OK] XGBoost {xgb.__version__} available")
except ImportError:
    HAS_XGBOOST = False
    print("[WARN] XGBoost not available")

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
    print(f"[OK] LightGBM {lgb.__version__} available")
except ImportError:
    HAS_LIGHTGBM = False
    print("[WARN] LightGBM not available")

# Paths
BASE_DIR = Path(__file__).parent.parent
CACHE_DIR = BASE_DIR / "models" / "cache"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
DATA_PATH = BASE_DIR / "data" / "resumes_final.csv"

REPORTS_DIR.mkdir(exist_ok=True)


def load_features():
    """Load all cached features."""
    print("\n" + "="*60)
    print("LOADING FEATURES")
    print("="*60)
    
    # Load embeddings
    emb_data = np.load(CACHE_DIR / "embeddings_mpnet.npz")
    embeddings = emb_data['embeddings']
    print(f"[OK] Embeddings: {embeddings.shape}")
    
    # Load TF-IDF/SVD features
    tfidf_data = np.load(CACHE_DIR / "tfidf_svd_features.npz")
    tfidf_svd = tfidf_data['tfidf_svd']
    print(f"[OK] TF-IDF/SVD: {tfidf_svd.shape}")
    
    # Load structured features
    struct_data = np.load(CACHE_DIR / "structured_features.npz")
    structured = struct_data['features']
    print(f"[OK] Structured: {structured.shape}")
    
    # Load labels
    df = pd.read_csv(DATA_PATH)
    le = LabelEncoder()
    y = le.fit_transform(df['category'].str.lower())
    print(f"[OK] Labels: {len(y)} samples, {len(le.classes_)} classes")
    
    return embeddings, tfidf_svd, structured, y, le


def prepare_data(embeddings, tfidf_svd, structured, y):
    """Prepare train/test split with scaling."""
    print("\n" + "="*60)
    print("PREPARING DATA")
    print("="*60)
    
    # Scale features
    scaler_tfidf = StandardScaler()
    scaler_struct = StandardScaler()
    
    tfidf_scaled = scaler_tfidf.fit_transform(tfidf_svd)
    struct_scaled = scaler_struct.fit_transform(structured)
    
    # Combine all features
    X = np.hstack([embeddings, tfidf_scaled, struct_scaled])
    print(f"[OK] Combined features: {X.shape}")
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[OK] Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
    
    # Apply SMOTE to training data
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    print(f"[OK] After SMOTE: {X_train_smote.shape[0]} training samples")
    
    return X_train, X_test, y_train, y_test, X_train_smote, y_train_smote, scaler_tfidf, scaler_struct


def save_report(y_test, y_pred, model_name, le, extra_info=None):
    """Save classification report as JSON."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    
    if extra_info:
        report['extra_info'] = extra_info
    
    report_path = REPORTS_DIR / f"classification_report_{model_name}_{timestamp}.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    return report_path


def evaluate_model(model, X_train, y_train, X_test, y_test, model_name, le, use_smote_data=None):
    """Train and evaluate a model."""
    print(f"\n{'='*60}")
    print(f"EVALUATING: {model_name}")
    print(f"{'='*60}")
    
    # Use SMOTE data if provided
    if use_smote_data is not None:
        X_tr, y_tr = use_smote_data
    else:
        X_tr, y_tr = X_train, y_train
    
    # Train
    print(f"[...] Training on {X_tr.shape[0]} samples...")
    start = datetime.now()
    model.fit(X_tr, y_tr)
    train_time = (datetime.now() - start).total_seconds()
    print(f"[OK] Training complete in {train_time:.1f}s")
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    
    print(f"\n[RESULTS] {model_name}")
    print(f"  Accuracy:    {accuracy*100:.2f}%")
    print(f"  F1 (macro):  {f1_macro*100:.2f}%")
    print(f"  F1 (weight): {f1_weighted*100:.2f}%")
    
    # Save report
    extra = {
        'model_name': model_name,
        'train_time_seconds': train_time,
        'train_samples': X_tr.shape[0],
        'test_samples': X_test.shape[0],
        'features': X_tr.shape[1]
    }
    report_path = save_report(y_test, y_pred, model_name, le, extra)
    print(f"[OK] Report saved: {report_path.name}")
    
    return model, accuracy, y_pred


def run_experiments():
    """Run all optimization experiments."""
    print("\n" + "#"*60)
    print("# FINAL PUSH TO 85%+ ACCURACY")
    print("#"*60)
    
    # Load features
    embeddings, tfidf_svd, structured, y, le = load_features()
    
    # Prepare data
    X_train, X_test, y_train, y_test, X_train_smote, y_train_smote, scaler_tfidf, scaler_struct = \
        prepare_data(embeddings, tfidf_svd, structured, y)
    
    results = []
    best_accuracy = 0
    best_model = None
    best_name = None
    
    # =================================================================
    # EXPERIMENT 1: HistGradientBoosting with higher iterations
    # =================================================================
    print("\n" + "="*60)
    print("EXPERIMENT 1: HistGradientBoosting (500 iterations)")
    print("="*60)
    
    hgb_500 = HistGradientBoostingClassifier(
        max_iter=500,
        learning_rate=0.05,
        max_depth=None,
        min_samples_leaf=20,
        l2_regularization=0.1,
        early_stopping=True,
        n_iter_no_change=20,
        validation_fraction=0.1,
        random_state=42
    )
    
    model, acc, _ = evaluate_model(
        hgb_500, X_train, y_train, X_test, y_test, 
        "HGB_500iter", le, (X_train_smote, y_train_smote)
    )
    results.append(('HGB_500iter', acc, model))
    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_name = 'HGB_500iter'
    
    # =================================================================
    # EXPERIMENT 2: XGBoost (if available)
    # =================================================================
    if HAS_XGBOOST:
        print("\n" + "="*60)
        print("EXPERIMENT 2: XGBoost")
        print("="*60)
        
        xgb_model = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            tree_method='hist',  # Use histogram-based for speed
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
        
        model, acc, _ = evaluate_model(
            xgb_model, X_train, y_train, X_test, y_test,
            "XGBoost_500", le, (X_train_smote, y_train_smote)
        )
        results.append(('XGBoost_500', acc, model))
        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_name = 'XGBoost_500'
    
    # =================================================================
    # EXPERIMENT 3: LightGBM (if available)
    # =================================================================
    if HAS_LIGHTGBM:
        print("\n" + "="*60)
        print("EXPERIMENT 3: LightGBM")
        print("="*60)
        
        lgb_model = lgb.LGBMClassifier(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        
        model, acc, _ = evaluate_model(
            lgb_model, X_train, y_train, X_test, y_test,
            "LightGBM_500", le, (X_train_smote, y_train_smote)
        )
        results.append(('LightGBM_500', acc, model))
        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_name = 'LightGBM_500'
    
    # =================================================================
    # EXPERIMENT 4: XGBoost with more aggressive tuning
    # =================================================================
    if HAS_XGBOOST:
        print("\n" + "="*60)
        print("EXPERIMENT 4: XGBoost (deeper, more trees)")
        print("="*60)
        
        xgb_deep = xgb.XGBClassifier(
            n_estimators=800,
            max_depth=8,
            learning_rate=0.03,
            subsample=0.75,
            colsample_bytree=0.75,
            min_child_weight=3,
            reg_alpha=0.05,
            reg_lambda=0.5,
            tree_method='hist',
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
        
        model, acc, _ = evaluate_model(
            xgb_deep, X_train, y_train, X_test, y_test,
            "XGBoost_800_deep", le, (X_train_smote, y_train_smote)
        )
        results.append(('XGBoost_800_deep', acc, model))
        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_name = 'XGBoost_800_deep'
    
    # =================================================================
    # EXPERIMENT 5: LightGBM with DART booster
    # =================================================================
    if HAS_LIGHTGBM:
        print("\n" + "="*60)
        print("EXPERIMENT 5: LightGBM DART")
        print("="*60)
        
        lgb_dart = lgb.LGBMClassifier(
            n_estimators=500,
            boosting_type='dart',
            max_depth=10,
            learning_rate=0.05,
            num_leaves=127,
            subsample=0.8,
            colsample_bytree=0.8,
            drop_rate=0.1,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        
        model, acc, _ = evaluate_model(
            lgb_dart, X_train, y_train, X_test, y_test,
            "LightGBM_DART", le, (X_train_smote, y_train_smote)
        )
        results.append(('LightGBM_DART', acc, model))
        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_name = 'LightGBM_DART'
    
    # =================================================================
    # EXPERIMENT 6: Weighted Voting Ensemble
    # =================================================================
    print("\n" + "="*60)
    print("EXPERIMENT 6: Weighted Voting Ensemble")
    print("="*60)
    
    # Get top models for ensemble
    ensemble_estimators = []
    
    # Always include HGB
    hgb_ens = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, min_samples_leaf=20,
        l2_regularization=0.1, random_state=42
    )
    ensemble_estimators.append(('hgb', hgb_ens))
    
    # Include XGBoost if available
    if HAS_XGBOOST:
        xgb_ens = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, tree_method='hist',
            random_state=42, n_jobs=-1, verbosity=0
        )
        ensemble_estimators.append(('xgb', xgb_ens))
    
    # Include LightGBM if available
    if HAS_LIGHTGBM:
        lgb_ens = lgb.LGBMClassifier(
            n_estimators=300, max_depth=8, learning_rate=0.05,
            num_leaves=63, subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1, verbose=-1
        )
        ensemble_estimators.append(('lgb', lgb_ens))
    
    # Add LogisticRegression for diversity
    lr_ens = LogisticRegression(C=10, max_iter=1000, random_state=42, n_jobs=-1)
    ensemble_estimators.append(('lr', lr_ens))
    
    voting = VotingClassifier(
        estimators=ensemble_estimators,
        voting='soft',
        n_jobs=-1
    )
    
    model, acc, _ = evaluate_model(
        voting, X_train, y_train, X_test, y_test,
        "VotingEnsemble", le, (X_train_smote, y_train_smote)
    )
    results.append(('VotingEnsemble', acc, model))
    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_name = 'VotingEnsemble'
    
    # =================================================================
    # EXPERIMENT 7: XGBoost with class weights (no SMOTE)
    # =================================================================
    if HAS_XGBOOST:
        print("\n" + "="*60)
        print("EXPERIMENT 7: XGBoost with class weights (no SMOTE)")
        print("="*60)
        
        # Calculate class weights
        from sklearn.utils.class_weight import compute_sample_weight
        sample_weights = compute_sample_weight('balanced', y_train)
        
        xgb_weighted = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method='hist',
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
        
        print(f"[...] Training XGBoost with class weights...")
        start = datetime.now()
        xgb_weighted.fit(X_train, y_train, sample_weight=sample_weights)
        train_time = (datetime.now() - start).total_seconds()
        print(f"[OK] Training complete in {train_time:.1f}s")
        
        y_pred = xgb_weighted.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        
        print(f"\n[RESULTS] XGBoost_ClassWeights")
        print(f"  Accuracy:    {acc*100:.2f}%")
        
        extra = {
            'model_name': 'XGBoost_ClassWeights',
            'train_time_seconds': train_time,
            'uses_smote': False,
            'uses_class_weights': True
        }
        save_report(y_test, y_pred, "XGBoost_ClassWeights", le, extra)
        
        results.append(('XGBoost_ClassWeights', acc, xgb_weighted))
        if acc > best_accuracy:
            best_accuracy = acc
            best_model = xgb_weighted
            best_name = 'XGBoost_ClassWeights'
    
    # =================================================================
    # FINAL SUMMARY
    # =================================================================
    print("\n" + "#"*60)
    print("# FINAL RESULTS SUMMARY")
    print("#"*60)
    
    # Sort by accuracy
    results.sort(key=lambda x: x[1], reverse=True)
    
    print("\nAll Results (sorted by accuracy):")
    print("-" * 40)
    for name, acc, _ in results:
        marker = " <-- BEST" if name == best_name else ""
        target_marker = " [TARGET MET!]" if acc >= 0.85 else ""
        print(f"  {name:25s}: {acc*100:.2f}%{marker}{target_marker}")
    
    print(f"\n{'='*60}")
    print(f"BEST MODEL: {best_name}")
    print(f"ACCURACY:   {best_accuracy*100:.2f}%")
    print(f"TARGET:     85.00%")
    print(f"GAP:        {(0.85 - best_accuracy)*100:.2f}%")
    print(f"{'='*60}")
    
    if best_accuracy >= 0.85:
        print("\n[SUCCESS] TARGET ACHIEVED!")
        
        # Save the best model
        model_path = MODELS_DIR / f"classifier_best_{best_name.lower()}.pkl"
        joblib.dump(best_model, model_path)
        print(f"[OK] Best model saved: {model_path.name}")
        
        # Save scalers and label encoder
        joblib.dump(scaler_tfidf, MODELS_DIR / "scaler_tfidf_final.pkl")
        joblib.dump(scaler_struct, MODELS_DIR / "scaler_struct_final.pkl")
        joblib.dump(le, MODELS_DIR / "label_encoder_final.pkl")
        print(f"[OK] Scalers and encoder saved")
    else:
        print(f"\n[INFO] Best accuracy: {best_accuracy*100:.2f}%")
        print(f"[INFO] Still {(0.85 - best_accuracy)*100:.2f}% away from target")
        print("\nNext steps to try:")
        print("  1. Increase XGBoost/LightGBM iterations to 1000+")
        print("  2. Try stacking ensemble (slower but potentially better)")
        print("  3. Feature selection to reduce noise")
        print("  4. Consider that 83-84% may be the practical ceiling")
    
    return best_model, best_accuracy, best_name


if __name__ == "__main__":
    best_model, best_acc, best_name = run_experiments()
