"""
Quick hyperparameter test - LogisticRegression only, 10 iterations
Verify the pipeline works before full tuning run
"""

import sys
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import loguniform
from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).parent))
from feature_engineering import extract_structured_features

# Config
RANDOM_STATE = 42
N_ITER = 10  # Quick test
SVD_COMPONENTS = 300

BASE_DIR = Path(__file__).parent.parent
DATA_PATH = BASE_DIR / "data" / "resumes_final.csv"
EMBEDDINGS_CACHE = BASE_DIR / "models" / "cache" / "embeddings_mpnet.npz"

print("Loading data...")
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} resumes, {df['category'].nunique()} categories")

X_text = df['resume_text'].values[:1000]  # LIMIT TO 1000 FOR QUICK TEST
y = df['category'].values[:1000]

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Load embeddings
print("Loading embeddings...")
embeddings_full = np.load(EMBEDDINGS_CACHE)['embeddings']
embeddings = embeddings_full[:1000]  # Match limited dataset

# TF-IDF
print("Extracting TF-IDF...")
tfidf_vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)
tfidf_features = tfidf_vectorizer.fit_transform(X_text).toarray()

# SVD
print(f"Applying SVD (300 components)...")
svd = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=RANDOM_STATE)
tfidf_reduced = svd.fit_transform(tfidf_features)
print(f"Explained variance: {svd.explained_variance_ratio_.sum() * 100:.2f}%")

# Structured features
print("Extracting structured features...")
structured_features = []
for text in X_text:
    features = extract_structured_features(text)
    structured_features.append([
        features['years_mentioned'], features['has_phd'], features['has_masters'],
        features['has_bachelors'], features['tech_skill_count'], features['soft_skill_count'],
        features['action_verb_count'], features['section_count'], features['skill_density'],
        features['avg_sentence_length'], features['has_certifications'], features['numeric_mentions']
    ])

structured_features = np.array(structured_features)
scaler = StandardScaler()
structured_scaled = scaler.fit_transform(structured_features)

# Combine
print("Combining features...")
X_combined = np.hstack([embeddings, tfidf_reduced, structured_scaled])
print(f"Combined shape: {X_combined.shape} (768 + 300 + 12 = {X_combined.shape[1]})")

# Split
X_train, X_test, y_train, y_test = train_test_split(X_combined, y_encoded, test_size=0.2, random_state=RANDOM_STATE, stratify=y_encoded)

# Tune LogisticRegression
print(f"\nTuning LogisticRegression ({N_ITER} iterations)...")
param_dist = {
    'C': loguniform(1e-3, 1e3),
    'solver': ['lbfgs', 'liblinear'],
    'max_iter': [1000]
}

lr = LogisticRegression(random_state=RANDOM_STATE, class_weight='balanced')
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

search = RandomizedSearchCV(lr, param_dist, n_iter=N_ITER, cv=cv, scoring='accuracy', n_jobs=-1, random_state=RANDOM_STATE, verbose=2)
search.fit(X_train, y_train)

print(f"\nBest params: {search.best_params_}")
print(f"Best CV score: {search.best_score_:.4f}")

# Test
y_pred = search.best_estimator_.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)
test_f1 = f1_score(y_test, y_pred, average='macro')

print(f"Test accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)")
print(f"Test F1-macro: {test_f1:.4f}")

print("\n[OK] Quick test complete!")
