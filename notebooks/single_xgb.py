"""
Single XGBoost Test - Minimal
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import json
from pathlib import Path
from datetime import datetime

print('[1] Loading cached features...')
emb = np.load('models/cache/embeddings_mpnet.npz')['embeddings']
tfidf = np.load('models/cache/tfidf_svd_features.npz')['tfidf_svd']
struct = np.load('models/cache/structured_features.npz')['features']

df = pd.read_csv('data/resumes_final.csv')
le = LabelEncoder()
y = le.fit_transform(df['category'].str.lower())

print(f'[2] Combining features...')
scaler_t, scaler_s = StandardScaler(), StandardScaler()
X = np.hstack([emb, scaler_t.fit_transform(tfidf), scaler_s.fit_transform(struct)])
print(f'    Shape: {X.shape}')

print('[3] Train/test split + SMOTE...')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_s, y_train_s = smote.fit_resample(X_train, y_train)
print(f'    Train after SMOTE: {X_train_s.shape[0]}')

print('[4] Training XGBoost (200 trees, hist)...')
model = xgb.XGBClassifier(
    n_estimators=200, 
    max_depth=6, 
    learning_rate=0.1, 
    subsample=0.8, 
    colsample_bytree=0.8, 
    tree_method='hist',
    random_state=42, 
    n_jobs=-1, 
    verbosity=1
)
model.fit(X_train_s, y_train_s)

print('[5] Evaluating...')
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f'\n*** XGBoost Accuracy: {acc*100:.2f}% ***')

# Save report
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
with open(f'reports/classification_report_XGB_200_{ts}.json', 'w') as f:
    json.dump(report, f, indent=2)
print(f'[OK] Report saved')

if acc >= 0.85:
    print('[SUCCESS] TARGET MET!')
else:
    print(f'[INFO] Gap to 85%: {(0.85-acc)*100:.2f}%')
