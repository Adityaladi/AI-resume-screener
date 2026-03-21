"""
Fast XGBoost/LightGBM Experiments
=================================
Focused tests with shorter training times.
"""

import numpy as np
import pandas as pd
import json
import joblib
import warnings
from datetime import datetime
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')

import xgboost as xgb
import lightgbm as lgb
print(f"[OK] XGBoost {xgb.__version__}")
print(f"[OK] LightGBM {lgb.__version__}")

BASE_DIR = Path(__file__).parent.parent
CACHE_DIR = BASE_DIR / "models" / "cache"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
DATA_PATH = BASE_DIR / "data" / "resumes_final.csv"

def load_and_prepare():
    """Load features and prepare data."""
    print("\n[LOADING DATA]")
    
    # Load all features
    emb = np.load(CACHE_DIR / "embeddings_mpnet.npz")['embeddings']
    tfidf = np.load(CACHE_DIR / "tfidf_svd_features.npz")['tfidf_svd']
    struct = np.load(CACHE_DIR / "structured_features.npz")['features']
    
    df = pd.read_csv(DATA_PATH)
    le = LabelEncoder()
    y = le.fit_transform(df['category'].str.lower())
    
    # Scale and combine
    scaler_t = StandardScaler()
    scaler_s = StandardScaler()
    X = np.hstack([emb, scaler_t.fit_transform(tfidf), scaler_s.fit_transform(struct)])
    print(f"[OK] Features: {X.shape}")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # SMOTE
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_s, y_train_s = smote.fit_resample(X_train, y_train)
    print(f"[OK] Train (SMOTE): {X_train_s.shape[0]}, Test: {X_test.shape[0]}")
    
    return X_train_s, X_test, y_train_s, y_test, le

def save_report(y_test, y_pred, name, le):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
    path = REPORTS_DIR / f"classification_report_{name}_{ts}.json"
    with open(path, 'w') as f:
        json.dump(report, f, indent=2)
    return path

def run():
    X_train, X_test, y_train, y_test, le = load_and_prepare()
    
    results = []
    
    # Test 1: XGBoost default
    print("\n[1] XGBoost (300 trees)")
    m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, 
                          subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                          random_state=42, n_jobs=-1, verbosity=0)
    m.fit(X_train, y_train)
    acc = accuracy_score(y_test, m.predict(X_test))
    print(f"    Accuracy: {acc*100:.2f}%")
    save_report(y_test, m.predict(X_test), "XGB_300", le)
    results.append(('XGB_300', acc, m))
    
    # Test 2: LightGBM default
    print("\n[2] LightGBM (300 trees)")
    m = lgb.LGBMClassifier(n_estimators=300, max_depth=8, learning_rate=0.05,
                           num_leaves=63, subsample=0.8, colsample_bytree=0.8,
                           random_state=42, n_jobs=-1, verbose=-1)
    m.fit(X_train, y_train)
    acc = accuracy_score(y_test, m.predict(X_test))
    print(f"    Accuracy: {acc*100:.2f}%")
    save_report(y_test, m.predict(X_test), "LGB_300", le)
    results.append(('LGB_300', acc, m))
    
    # Test 3: XGBoost deeper
    print("\n[3] XGBoost (400 trees, deeper)")
    m = xgb.XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.03,
                          subsample=0.75, colsample_bytree=0.75, min_child_weight=3,
                          reg_alpha=0.05, reg_lambda=0.5, tree_method='hist',
                          random_state=42, n_jobs=-1, verbosity=0)
    m.fit(X_train, y_train)
    acc = accuracy_score(y_test, m.predict(X_test))
    print(f"    Accuracy: {acc*100:.2f}%")
    save_report(y_test, m.predict(X_test), "XGB_400_deep", le)
    results.append(('XGB_400_deep', acc, m))
    
    # Test 4: LightGBM DART
    print("\n[4] LightGBM DART (300 trees)")
    m = lgb.LGBMClassifier(n_estimators=300, boosting_type='dart', max_depth=10,
                           learning_rate=0.05, num_leaves=127, subsample=0.8,
                           colsample_bytree=0.8, drop_rate=0.1,
                           random_state=42, n_jobs=-1, verbose=-1)
    m.fit(X_train, y_train)
    acc = accuracy_score(y_test, m.predict(X_test))
    print(f"    Accuracy: {acc*100:.2f}%")
    save_report(y_test, m.predict(X_test), "LGB_DART", le)
    results.append(('LGB_DART', acc, m))
    
    # Test 5: XGBoost with class weights (no SMOTE)
    print("\n[5] XGBoost with class weights")
    from sklearn.utils.class_weight import compute_sample_weight
    
    # Reload without SMOTE
    emb = np.load(CACHE_DIR / "embeddings_mpnet.npz")['embeddings']
    tfidf = np.load(CACHE_DIR / "tfidf_svd_features.npz")['tfidf_svd']
    struct = np.load(CACHE_DIR / "structured_features.npz")['features']
    df = pd.read_csv(DATA_PATH)
    le2 = LabelEncoder()
    y_all = le2.fit_transform(df['category'].str.lower())
    scaler_t = StandardScaler()
    scaler_s = StandardScaler()
    X_all = np.hstack([emb, scaler_t.fit_transform(tfidf), scaler_s.fit_transform(struct)])
    X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2, random_state=42, stratify=y_all)
    
    weights = compute_sample_weight('balanced', y_tr)
    m = xgb.XGBClassifier(n_estimators=400, max_depth=7, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                          random_state=42, n_jobs=-1, verbosity=0)
    m.fit(X_tr, y_tr, sample_weight=weights)
    acc = accuracy_score(y_te, m.predict(X_te))
    print(f"    Accuracy: {acc*100:.2f}%")
    save_report(y_te, m.predict(X_te), "XGB_ClassWeight", le2)
    results.append(('XGB_ClassWeight', acc, m))
    
    # Test 6: LightGBM with is_unbalance
    print("\n[6] LightGBM with is_unbalance")
    m = lgb.LGBMClassifier(n_estimators=400, max_depth=8, learning_rate=0.05,
                           num_leaves=63, subsample=0.8, colsample_bytree=0.8,
                           is_unbalance=True, random_state=42, n_jobs=-1, verbose=-1)
    m.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, m.predict(X_te))
    print(f"    Accuracy: {acc*100:.2f}%")
    save_report(y_te, m.predict(X_te), "LGB_Unbalance", le2)
    results.append(('LGB_Unbalance', acc, m))
    
    # Summary
    print("\n" + "="*50)
    print("RESULTS SUMMARY")
    print("="*50)
    results.sort(key=lambda x: x[1], reverse=True)
    for name, acc, _ in results:
        marker = " [TARGET!]" if acc >= 0.85 else ""
        print(f"  {name:20s}: {acc*100:.2f}%{marker}")
    
    best_name, best_acc, best_model = results[0]
    print(f"\nBest: {best_name} @ {best_acc*100:.2f}%")
    print(f"Gap to 85%: {(0.85 - best_acc)*100:.2f}%")
    
    if best_acc >= 0.85:
        joblib.dump(best_model, MODELS_DIR / f"classifier_best_{best_name.lower()}.pkl")
        print(f"[SAVED] Best model")

if __name__ == "__main__":
    run()
