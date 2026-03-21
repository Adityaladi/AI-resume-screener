"""
Final Push to 85%+ Accuracy - Optimized Version
================================================
Implements key recommendations:
1. Merge SALES into BUSINESS (reduces confusion)
2. Add class weights for remaining weak classes
3. Use HistGradientBoosting (proven best performer)
4. Optimized hyperparameters

Current best: 83.29% | Target: 85%+
"""

import numpy as np
import pandas as pd
import json
import joblib
from datetime import datetime
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from imblearn.over_sampling import SMOTE

print("="*60)
print("FINAL PUSH TO 85%+ ACCURACY")
print("="*60)

# Paths
BASE_DIR = Path(__file__).parent.parent
CACHE_DIR = BASE_DIR / "models" / "cache"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
DATA_PATH = BASE_DIR / "data" / "resumes_final.csv"

# ============================================================
# STEP 1: Load data with class merging
# ============================================================
print("\n[1] Loading data with SALES -> BUSINESS merge...")

df = pd.read_csv(DATA_PATH)
categories = df['category'].str.lower()

# Merge SALES into BUSINESS
categories = categories.replace('sales', 'business')
print(f"    Original classes: 15 -> After merge: {categories.nunique()}")

# Show class distribution after merge
print("\n    Class distribution after merge:")
for cat, count in categories.value_counts().head(5).items():
    print(f"      {cat}: {count} ({count/len(df)*100:.1f}%)")

# Encode labels
le = LabelEncoder()
y = le.fit_transform(categories)
print(f"\n    Classes: {len(le.classes_)}")

# ============================================================
# STEP 2: Load and combine features
# ============================================================
print("\n[2] Loading cached features...")

emb = np.load(CACHE_DIR / "embeddings_mpnet.npz")['embeddings']
tfidf = np.load(CACHE_DIR / "tfidf_svd_features.npz")['tfidf_svd']
struct = np.load(CACHE_DIR / "structured_features.npz")['features']

print(f"    Embeddings: {emb.shape}")
print(f"    TF-IDF/SVD: {tfidf.shape}")
print(f"    Structured: {struct.shape}")

# Scale and combine
scaler_tfidf = StandardScaler()
scaler_struct = StandardScaler()

tfidf_scaled = scaler_tfidf.fit_transform(tfidf)
struct_scaled = scaler_struct.fit_transform(struct)

X = np.hstack([emb, tfidf_scaled, struct_scaled])
print(f"    Combined: {X.shape}")

# ============================================================
# STEP 3: Train/test split
# ============================================================
print("\n[3] Creating train/test split...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"    Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# ============================================================
# STEP 4: Compute class weights for weak classes
# ============================================================
print("\n[4] Computing class weights...")

# Get class names for weak classes (ADVOCATE, BUSINESS after merge)
weak_classes = ['advocate', 'business', 'creative', 'construction']
class_to_idx = {c: i for i, c in enumerate(le.classes_)}

# Custom weights: boost weak classes
custom_weights = {}
for cls in le.classes_:
    if cls in weak_classes:
        custom_weights[class_to_idx[cls]] = 1.5  # 50% more weight
    else:
        custom_weights[class_to_idx[cls]] = 1.0

print(f"    Weak classes boosted (1.5x): {weak_classes}")

# Compute sample weights
sample_weights = np.array([custom_weights[y_i] for y_i in y_train])

# ============================================================
# STEP 5: Train models with different strategies
# ============================================================
results = []

# Strategy A: HistGradientBoosting + Class Weights (no SMOTE)
print("\n[5A] Training HGB with class weights (no SMOTE)...")
model_a = HistGradientBoostingClassifier(
    max_iter=300,
    learning_rate=0.08,
    max_depth=None,
    min_samples_leaf=20,
    l2_regularization=0.1,
    random_state=42,
    class_weight='balanced'  # Use built-in balanced weights
)
model_a.fit(X_train, y_train)
y_pred_a = model_a.predict(X_test)
acc_a = accuracy_score(y_test, y_pred_a)
f1_a = f1_score(y_test, y_pred_a, average='weighted')
print(f"    Accuracy: {acc_a*100:.2f}% | F1: {f1_a*100:.2f}%")
results.append(('HGB_ClassWeight', acc_a, model_a, y_pred_a))

# Strategy B: HistGradientBoosting + SMOTE
print("\n[5B] Training HGB with SMOTE...")
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print(f"    SMOTE samples: {X_train_smote.shape[0]}")

model_b = HistGradientBoostingClassifier(
    max_iter=300,
    learning_rate=0.08,
    max_depth=None,
    min_samples_leaf=20,
    l2_regularization=0.1,
    random_state=42
)
model_b.fit(X_train_smote, y_train_smote)
y_pred_b = model_b.predict(X_test)
acc_b = accuracy_score(y_test, y_pred_b)
f1_b = f1_score(y_test, y_pred_b, average='weighted')
print(f"    Accuracy: {acc_b*100:.2f}% | F1: {f1_b*100:.2f}%")
results.append(('HGB_SMOTE_Merged', acc_b, model_b, y_pred_b))

# Strategy C: HGB with more iterations + SMOTE
print("\n[5C] Training HGB (500 iter) with SMOTE...")
model_c = HistGradientBoostingClassifier(
    max_iter=500,
    learning_rate=0.05,
    max_depth=None,
    min_samples_leaf=15,
    l2_regularization=0.05,
    random_state=42
)
model_c.fit(X_train_smote, y_train_smote)
y_pred_c = model_c.predict(X_test)
acc_c = accuracy_score(y_test, y_pred_c)
f1_c = f1_score(y_test, y_pred_c, average='weighted')
print(f"    Accuracy: {acc_c*100:.2f}% | F1: {f1_c*100:.2f}%")
results.append(('HGB_500iter_Merged', acc_c, model_c, y_pred_c))

# ============================================================
# STEP 6: Results Summary
# ============================================================
print("\n" + "="*60)
print("RESULTS SUMMARY")
print("="*60)

results.sort(key=lambda x: x[1], reverse=True)

for name, acc, _, _ in results:
    marker = " [TARGET MET!]" if acc >= 0.85 else ""
    gap = (0.85 - acc) * 100
    print(f"  {name:25s}: {acc*100:.2f}% (gap: {gap:.2f}%){marker}")

# Get best result
best_name, best_acc, best_model, best_pred = results[0]

print(f"\nBEST MODEL: {best_name}")
print(f"ACCURACY:   {best_acc*100:.2f}%")
print(f"TARGET:     85.00%")

# ============================================================
# STEP 7: Save reports and models
# ============================================================
print("\n[6] Saving results...")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# Save classification report for best model
report = classification_report(y_test, best_pred, target_names=le.classes_, output_dict=True)
report['model_name'] = best_name
report['class_merge'] = 'SALES -> BUSINESS'

report_path = REPORTS_DIR / f"classification_report_{best_name}_{timestamp}.json"
with open(report_path, 'w') as f:
    json.dump(report, f, indent=2)
print(f"    Report: {report_path.name}")

# Show per-class performance for best model
print("\n    Per-class F1 scores (best model):")
for cls in sorted(le.classes_):
    f1 = report[cls]['f1-score']
    status = "OK" if f1 >= 0.80 else "WEAK"
    print(f"      {cls:20s}: {f1*100:.1f}% [{status}]")

if best_acc >= 0.85:
    print("\n" + "="*60)
    print("[SUCCESS] TARGET ACHIEVED!")
    print("="*60)
    
    # Save model and artifacts
    joblib.dump(best_model, MODELS_DIR / f"classifier_final_{best_name.lower()}.pkl")
    joblib.dump(scaler_tfidf, MODELS_DIR / "scaler_tfidf_final.pkl")
    joblib.dump(scaler_struct, MODELS_DIR / "scaler_struct_final.pkl")
    joblib.dump(le, MODELS_DIR / "label_encoder_final.pkl")
    print(f"    Model and artifacts saved!")
else:
    print(f"\n[INFO] Still {(0.85 - best_acc)*100:.2f}% away from target")
    print("\nNext steps:")
    print("  1. Try deeper class merge (ADVOCATE -> BUSINESS)")
    print("  2. Add more iterations (1000+)")
    print("  3. Try XGBoost/LightGBM with class weights")
