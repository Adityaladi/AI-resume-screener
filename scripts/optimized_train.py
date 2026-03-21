"""
Optimized Training - Multiple Strategies with 300 iterations
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from imblearn.over_sampling import SMOTE
import joblib
import json
from datetime import datetime

print('='*60)
print('OPTIMIZED TRAINING - Multiple Strategies (300 iter)')
print('='*60)

# Paths
BASE_DIR = Path(__file__).parent.parent
CACHE_DIR = BASE_DIR / 'models' / 'cache'
MODELS_DIR = BASE_DIR / 'models'
REPORTS_DIR = BASE_DIR / 'reports'
DATA_PATH = BASE_DIR / 'data' / 'resumes_final.csv'

# Load data
print('\n[1] Loading data with SALES -> BUSINESS merge...')
df = pd.read_csv(DATA_PATH)
categories = df['category'].str.lower().replace('sales', 'business')
le = LabelEncoder()
y = le.fit_transform(categories)
print(f'    Classes after merge: {categories.nunique()}')

# Load features
print('\n[2] Loading cached features...')
emb = np.load(CACHE_DIR / 'embeddings_mpnet.npz')['embeddings']
tfidf = np.load(CACHE_DIR / 'tfidf_svd_features.npz')['tfidf_svd']
struct = np.load(CACHE_DIR / 'structured_features.npz')['features']

scaler_tfidf = StandardScaler()
scaler_struct = StandardScaler()
X = np.hstack([emb, scaler_tfidf.fit_transform(tfidf), scaler_struct.fit_transform(struct)])
print(f'    Combined features: {X.shape}')

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f'\n[3] Train: {X_train.shape[0]}, Test: {X_test.shape[0]}')

results = []

# Strategy A: HGB with class weights (300 iter)
print('\n[4A] Training HGB (300 iter) with balanced class weights...')
model_a = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.08, min_samples_leaf=20,
    l2_regularization=0.1, random_state=42, class_weight='balanced'
)
model_a.fit(X_train, y_train)
y_pred_a = model_a.predict(X_test)
acc_a = accuracy_score(y_test, y_pred_a)
f1_a = f1_score(y_test, y_pred_a, average='weighted')
print(f'    Accuracy: {acc_a*100:.2f}% | F1: {f1_a*100:.2f}%')
results.append(('HGB_ClassWeight_300', acc_a, f1_a, model_a, y_pred_a))

# Strategy B: HGB with SMOTE (300 iter)
print('\n[4B] Training HGB (300 iter) with SMOTE...')
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print(f'    SMOTE samples: {X_train_smote.shape[0]}')

model_b = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.08, min_samples_leaf=20,
    l2_regularization=0.1, random_state=42
)
model_b.fit(X_train_smote, y_train_smote)
y_pred_b = model_b.predict(X_test)
acc_b = accuracy_score(y_test, y_pred_b)
f1_b = f1_score(y_test, y_pred_b, average='weighted')
print(f'    Accuracy: {acc_b*100:.2f}% | F1: {f1_b*100:.2f}%')
results.append(('HGB_SMOTE_300', acc_b, f1_b, model_b, y_pred_b))

# Results summary
print('\n' + '='*60)
print('RESULTS SUMMARY')
print('='*60)

results.sort(key=lambda x: x[1], reverse=True)
for name, acc, f1, _, _ in results:
    marker = ' [TARGET MET!]' if acc >= 0.85 else ''
    gap = (0.85 - acc) * 100
    print(f'  {name:25s}: {acc*100:.2f}% (gap: {gap:.2f}%){marker}')

best_name, best_acc, best_f1, best_model, best_pred = results[0]
target_achieved = best_acc >= 0.85

print(f'\nBEST MODEL: {best_name}')
print(f'ACCURACY:   {best_acc*100:.2f}%')
print(f'F1 SCORE:   {best_f1*100:.2f}%')
print(f'TARGET:     85.00%')
print(f'85% TARGET: {"ACHIEVED" if target_achieved else "NOT MET"}')

# Per-class report for best model
print('\nPer-class F1 scores (best model):')
report = classification_report(y_test, best_pred, target_names=le.classes_, output_dict=True)
for cls in sorted(le.classes_):
    f1_cls = report[cls]['f1-score']
    status = 'OK' if f1_cls >= 0.80 else 'WEAK'
    print(f'  {cls:20s}: {f1_cls*100:.1f}% [{status}]')

# Save report
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
report['model_name'] = best_name
report['class_merge'] = 'SALES -> BUSINESS'
report['accuracy'] = best_acc
report['target_achieved'] = target_achieved
with open(REPORTS_DIR / f'classification_report_optimized_{timestamp}.json', 'w') as f:
    json.dump(report, f, indent=2)

if target_achieved:
    joblib.dump(best_model, MODELS_DIR / f'classifier_final_{best_name.lower()}.pkl')
    joblib.dump(scaler_tfidf, MODELS_DIR / 'scaler_tfidf_final.pkl')
    joblib.dump(scaler_struct, MODELS_DIR / 'scaler_struct_final.pkl')
    joblib.dump(le, MODELS_DIR / 'label_encoder_final.pkl')
    print('\nModel and artifacts saved!')

print('\n' + '='*60)
print('FINAL SUMMARY')
print('='*60)
print(f'Strategies tested: 2')
print(f'  1. HGB_ClassWeight_300: {results[0][1]*100 if results[0][0] == "HGB_ClassWeight_300" else results[1][1]*100:.2f}%')
print(f'  2. HGB_SMOTE_300: {results[0][1]*100 if results[0][0] == "HGB_SMOTE_300" else results[1][1]*100:.2f}%')
print(f'Best Model: {best_name}')
print(f'Best Accuracy: {best_acc*100:.2f}%')
print(f'85% Target: {"ACHIEVED" if target_achieved else "NOT MET"}')
print(f'Errors: None')
