import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import json
import sys
from datetime import datetime
import time

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)

print('Loading cached features...')
start = time.time()

# Load cached features
emb = np.load('models/cache/embeddings_mpnet.npz')['embeddings']
tfidf = np.load('models/cache/tfidf_svd_features.npz')['tfidf_svd']
struct = np.load('models/cache/structured_features.npz')['features']

print(f'Embeddings shape: {emb.shape}')
print(f'TF-IDF shape: {tfidf.shape}')
print(f'Structured shape: {struct.shape}')

df = pd.read_csv('data/resumes_final.csv')
le = LabelEncoder()
y = le.fit_transform(df['category'].str.lower())

print(f'Labels: {len(le.classes_)} classes, {len(y)} samples')

# Combine and reduce features with PCA for speed
scaler_t, scaler_s = StandardScaler(), StandardScaler()
X_full = np.hstack([emb, scaler_t.fit_transform(tfidf), scaler_s.fit_transform(struct)])
print(f'Full features shape: {X_full.shape}')

# PCA to reduce dimensionality for faster training
print('Applying PCA to reduce to 256 dimensions...')
pca = PCA(n_components=256, random_state=42)
X = pca.fit_transform(X_full)
print(f'Reduced features shape: {X.shape} (variance retained: {pca.explained_variance_ratio_.sum()*100:.1f}%)')

# Split WITHOUT SMOTE first for faster test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f'Training samples: {X_train.shape[0]}')

print('Training XGBoost (100 estimators, no SMOTE for speed)...')

# Train XGBoost - FASTEST config
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.2, 
    subsample=0.8, 
    colsample_bytree=0.8,
    tree_method='hist',
    max_bin=64,
    random_state=42, 
    n_jobs=-1, 
    verbosity=0
)
model.fit(X_train, y_train)

print(f'Training completed in {time.time()-start:.1f}s')
print('Evaluating...')
# Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f'XGBoost Accuracy: {acc*100:.2f}%')

# Save report
ts = datetime.now().strftime('%Y%m%d_%H%M%S')
report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
with open(f'reports/classification_report_XGB_200_{ts}.json', 'w') as f:
    json.dump(report, f, indent=2)
print(f'Report saved to reports/classification_report_XGB_200_{ts}.json')
print(f'Gap to 85%: {(0.85-acc)*100:.2f}%')
