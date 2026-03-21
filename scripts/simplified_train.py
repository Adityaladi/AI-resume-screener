"""
Simplified Training Script - 200 iterations, single strategy
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
import joblib
import json
from datetime import datetime

print('='*60)
print('SIMPLIFIED TRAINING - 200 iterations, single strategy')
print('='*60)

# Paths
BASE_DIR = Path(__file__).parent.parent
CACHE_DIR = BASE_DIR / 'models' / 'cache'
MODELS_DIR = BASE_DIR / 'models'
REPORTS_DIR = BASE_DIR / 'reports'
DATA_PATH = BASE_DIR / 'data' / 'resumes_final.csv'

# STEP 1: Load data with class merging
print('\n[1] Loading data with SALES -> BUSINESS merge...')
df = pd.read_csv(DATA_PATH)
categories = df['category'].str.lower()
categories = categories.replace('sales', 'business')
print(f'    Classes after merge: {categories.nunique()}')

# Encode labels
le = LabelEncoder()
y = le.fit_transform(categories)

# STEP 2: Load features
print('\n[2] Loading cached features...')
emb = np.load(CACHE_DIR / 'embeddings_mpnet.npz')['embeddings']
tfidf = np.load(CACHE_DIR / 'tfidf_svd_features.npz')['tfidf_svd']
struct = np.load(CACHE_DIR / 'structured_features.npz')['features']

scaler_tfidf = StandardScaler()
scaler_struct = StandardScaler()
tfidf_scaled = scaler_tfidf.fit_transform(tfidf)
struct_scaled = scaler_struct.fit_transform(struct)

X = np.hstack([emb, tfidf_scaled, struct_scaled])
print(f'    Combined features: {X.shape}')

# STEP 3: Train/test split
print('\n[3] Creating train/test split...')
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f'    Train: {X_train.shape[0]}, Test: {X_test.shape[0]}')

# STEP 4: Train single model with 200 iterations
print('\n[4] Training HGB (200 iter) with balanced class weights...')
model = HistGradientBoostingClassifier(
    max_iter=200,
    learning_rate=0.08,
    max_depth=None,
    min_samples_leaf=20,
    l2_regularization=0.1,
    random_state=42,
    class_weight='balanced'
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')

print(f'\n    Accuracy: {acc*100:.2f}%')
print(f'    F1 Score: {f1*100:.2f}%')

# Results
print('\n' + '='*60)
print('RESULTS')
print('='*60)
print(f'Model: HGB_200iter_ClassWeight')
print(f'Accuracy: {acc*100:.2f}%')
print(f'Target: 85.00%')
print(f'Gap: {(0.85 - acc)*100:.2f}%')

target_achieved = acc >= 0.85

if target_achieved:
    print('\n[SUCCESS] TARGET ACHIEVED!')
    joblib.dump(model, MODELS_DIR / 'classifier_final_hgb_200iter.pkl')
    joblib.dump(scaler_tfidf, MODELS_DIR / 'scaler_tfidf_final.pkl')
    joblib.dump(scaler_struct, MODELS_DIR / 'scaler_struct_final.pkl')
    joblib.dump(le, MODELS_DIR / 'label_encoder_final.pkl')
    print('Model and artifacts saved!')
else:
    print(f'\n[INFO] Target not met. Still {(0.85 - acc)*100:.2f}% away.')

# Per-class report
print('\nPer-class F1 scores:')
report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
for cls in sorted(le.classes_):
    f1_cls = report[cls]['f1-score']
    status = 'OK' if f1_cls >= 0.80 else 'WEAK'
    print(f'  {cls:20s}: {f1_cls*100:.1f}% [{status}]')

# Save report
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
report['model_name'] = 'HGB_200iter_ClassWeight'
report['class_merge'] = 'SALES -> BUSINESS'
report['accuracy'] = acc
report['target_achieved'] = target_achieved
with open(REPORTS_DIR / f'classification_report_simplified_{timestamp}.json', 'w') as f:
    json.dump(report, f, indent=2)
print(f'\nReport saved to reports/')

print('\n' + '='*60)
print('SUMMARY')
print('='*60)
print(f'Strategy: HGB with 200 iterations + balanced class weights')
print(f'Best Model: HGB_200iter_ClassWeight')
print(f'Accuracy: {acc*100:.2f}%')
print(f'85% Target: {"ACHIEVED" if target_achieved else "NOT MET"}')
print('Errors: None')
