import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import json
import sys
from datetime import datetime
import time

sys.stdout.reconfigure(line_buffering=True)

print('=== XGBoost Training (Full Config) ===')
start = time.time()

# Load cached features
emb = np.load('models/cache/embeddings_mpnet.npz')['embeddings']
tfidf = np.load('models/cache/tfidf_svd_features.npz')['tfidf_svd']
struct = np.load('models/cache/structured_features.npz')['features']

print(f'Loaded: emb={emb.shape}, tfidf={tfidf.shape}, struct={struct.shape}')

df = pd.read_csv('data/resumes_final.csv')
le = LabelEncoder()
y = le.fit_transform(df['category'].str.lower())

# Combine features
scaler_t, scaler_s = StandardScaler(), StandardScaler()
X = np.hstack([emb, scaler_t.fit_transform(tfidf), scaler_s.fit_transform(struct)])
print(f'Combined: {X.shape}')

# Split and SMOTE
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print('Applying SMOTE...')
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_s, y_train_s = smote.fit_resample(X_train, y_train)
print(f'After SMOTE: {X_train_s.shape[0]} samples')

print('Training XGBoost (200 estimators)...')
model = xgb.XGBClassifier(
    n_estimators=200, 
    max_depth=6, 
    learning_rate=0.1, 
    subsample=0.8, 
    colsample_bytree=0.8, 
    tree_method='hist',
    random_state=42, 
    n_jobs=-1, 
    verbosity=0
)
model.fit(X_train_s, y_train_s)
print(f'Training time: {time.time()-start:.1f}s')

# Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f'\n*** XGBoost Accuracy: {acc*100:.2f}% ***')

# Save report
ts = datetime.now().strftime('%Y%m%d_%H%M%S')
report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
with open(f'reports/classification_report_XGB_200_{ts}.json', 'w') as f:
    json.dump(report, f, indent=2)
print(f'Report: reports/classification_report_XGB_200_{ts}.json')
print(f'Gap to 85%: {(0.85-acc)*100:.2f}%')
