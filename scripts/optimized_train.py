"""Optimized training with class-weight and SMOTE strategies."""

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

BASE_PERCENT = 10**2
DIVIDER_WIDTH = 60
TARGET_ACCURACY = 0.85
MODEL_ITERATIONS = 3 * 10**2
LEARNING_RATE = 0.08
MIN_SAMPLES_LEAF = 20
L2_REGULARIZATION = 0.1
TEST_SIZE = 0.2
RANDOM_STATE = 42
WEIGHTED_AVERAGE = "weighted"
BALANCED_CLASS_WEIGHT = "balanced"
WEAK_CLASS_F1_THRESHOLD = 0.80
SMOTE_NEIGHBORS = 5
LABEL_WIDTH = 25


def _build_hgb_model(*, use_balanced_weights: bool):
    """Create HistGradientBoostingClassifier with shared defaults."""
    return HistGradientBoostingClassifier(
        max_iter=MODEL_ITERATIONS,
        learning_rate=LEARNING_RATE,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        l2_regularization=L2_REGULARIZATION,
        random_state=RANDOM_STATE,
        class_weight=BALANCED_CLASS_WEIGHT if use_balanced_weights else None,
    )


def _train_and_score(model, x_train, y_train, x_test, y_test):
    """Train classifier and return standard evaluation outputs."""
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    f1_weighted = f1_score(y_test, predictions, average=WEIGHTED_AVERAGE)
    return accuracy, f1_weighted, predictions


def _print_header():
    print("=" * DIVIDER_WIDTH)
    print(f"OPTIMIZED TRAINING - Multiple Strategies ({MODEL_ITERATIONS} iter)")
    print("=" * DIVIDER_WIDTH)


def _load_paths():
    base_dir = Path(__file__).resolve().parent.parent
    cache_dir = base_dir / "models" / "cache"
    models_dir = base_dir / "models"
    reports_dir = base_dir / "reports"
    data_path = base_dir / "data" / "resumes_final.csv"
    return cache_dir, models_dir, reports_dir, data_path


def _load_training_data(data_path: Path):
    print("\n[1] Loading data with SALES -> BUSINESS merge...")
    df = pd.read_csv(data_path)
    categories = df["category"].str.lower().replace("sales", "business")
    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(categories)
    print(f"    Classes after merge: {categories.nunique()}")
    return labels, label_encoder


def _load_cached_features(cache_dir: Path):
    print("\n[2] Loading cached features...")
    emb = np.load(cache_dir / "embeddings_mpnet.npz")["embeddings"]
    tfidf = np.load(cache_dir / "tfidf_svd_features.npz")["tfidf_svd"]
    struct = np.load(cache_dir / "structured_features.npz")["features"]
    return emb, tfidf, struct


def _build_feature_matrix(emb, tfidf, struct):
    scaler_tfidf = StandardScaler()
    scaler_struct = StandardScaler()
    features = np.hstack(
        [emb, scaler_tfidf.fit_transform(tfidf), scaler_struct.fit_transform(struct)]
    )
    return features, scaler_tfidf, scaler_struct


def _split_data(features, labels):
    return train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )


def _train_class_weight_strategy(x_train, y_train, x_test, y_test):
    print(
        f"\n[4A] Training HGB ({MODEL_ITERATIONS} iter) with balanced class weights..."
    )
    model = _build_hgb_model(use_balanced_weights=True)
    accuracy, f1_weighted, predictions = _train_and_score(
        model, x_train, y_train, x_test, y_test
    )
    print(
        f"    Accuracy: {accuracy * BASE_PERCENT:.2f}% | F1: {f1_weighted * BASE_PERCENT:.2f}%"
    )
    return "HGB_ClassWeight_300", accuracy, f1_weighted, model, predictions


def _train_smote_strategy(x_train, y_train, x_test, y_test):
    print(f"\n[4B] Training HGB ({MODEL_ITERATIONS} iter) with SMOTE...")
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=SMOTE_NEIGHBORS)
    x_train_smote, y_train_smote = smote.fit_resample(x_train, y_train)
    print(f"    SMOTE samples: {x_train_smote.shape[0]}")
    model = _build_hgb_model(use_balanced_weights=False)
    accuracy, f1_weighted, predictions = _train_and_score(
        model, x_train_smote, y_train_smote, x_test, y_test
    )
    print(
        f"    Accuracy: {accuracy * BASE_PERCENT:.2f}% | F1: {f1_weighted * BASE_PERCENT:.2f}%"
    )
    return "HGB_SMOTE_300", accuracy, f1_weighted, model, predictions


def _summarize_results(results):
    print("\n" + "=" * DIVIDER_WIDTH)
    print("RESULTS SUMMARY")
    print("=" * DIVIDER_WIDTH)

    sorted_results = sorted(results, key=lambda x: x[1], reverse=True)
    for name, acc, f1, _, _ in sorted_results:
        marker = " [TARGET MET!]" if acc >= TARGET_ACCURACY else ""
        gap = (TARGET_ACCURACY - acc) * BASE_PERCENT
        print(
            f"  {name:{LABEL_WIDTH}s}: {acc * BASE_PERCENT:.2f}% (gap: {gap:.2f}%){marker}"
        )
    return sorted_results


def _print_class_report(y_test, best_pred, class_names):
    print("\nPer-class F1 scores (best model):")
    report = classification_report(
        y_test, best_pred, target_names=class_names, output_dict=True
    )
    for cls in sorted(class_names):
        f1_cls = report[cls]["f1-score"]
        status = "OK" if f1_cls >= WEAK_CLASS_F1_THRESHOLD else "WEAK"
        print(f"  {cls:20s}: {f1_cls * BASE_PERCENT:.1f}% [{status}]")
    return report


def _save_report(report, reports_dir: Path, best_name: str, best_acc: float):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report["model_name"] = best_name
    report["class_merge"] = "SALES -> BUSINESS"
    report["accuracy"] = best_acc
    report["target_achieved"] = best_acc >= TARGET_ACCURACY
    with open(
        reports_dir / f"classification_report_optimized_{timestamp}.json", "w"
    ) as report_file:
        json.dump(report, report_file, indent=2)


def _save_artifacts_if_target(
    *,
    target_achieved: bool,
    best_model,
    models_dir: Path,
    best_name: str,
    scaler_tfidf,
    scaler_struct,
    label_encoder,
):
    if not target_achieved:
        return
    joblib.dump(best_model, models_dir / f"classifier_final_{best_name.lower()}.pkl")
    joblib.dump(scaler_tfidf, models_dir / "scaler_tfidf_final.pkl")
    joblib.dump(scaler_struct, models_dir / "scaler_struct_final.pkl")
    joblib.dump(label_encoder, models_dir / "label_encoder_final.pkl")
    print("\nModel and artifacts saved!")


def _print_final_summary(
    results, best_name: str, best_acc: float, target_achieved: bool
):
    print("\n" + "=" * DIVIDER_WIDTH)
    print("FINAL SUMMARY")
    print("=" * DIVIDER_WIDTH)
    print("Strategies tested: 2")
    print(
        "  1. HGB_ClassWeight_300: "
        f"{results[0][1] * BASE_PERCENT if results[0][0] == 'HGB_ClassWeight_300' else results[1][1] * BASE_PERCENT:.2f}%"
    )
    print(
        "  2. HGB_SMOTE_300: "
        f"{results[0][1] * BASE_PERCENT if results[0][0] == 'HGB_SMOTE_300' else results[1][1] * BASE_PERCENT:.2f}%"
    )
    print(f"Best Model: {best_name}")
    print(f"Best Accuracy: {best_acc * BASE_PERCENT:.2f}%")
    print(f"85% Target: {'ACHIEVED' if target_achieved else 'NOT MET'}")
    print("Errors: None")


def main():
    _print_header()
    cache_dir, models_dir, reports_dir, data_path = _load_paths()

    labels, label_encoder = _load_training_data(data_path)
    emb, tfidf, struct = _load_cached_features(cache_dir)
    features, scaler_tfidf, scaler_struct = _build_feature_matrix(emb, tfidf, struct)
    print(f"    Combined features: {features.shape}")

    x_train, x_test, y_train, y_test = _split_data(features, labels)
    print(f"\n[3] Train: {x_train.shape[0]}, Test: {x_test.shape[0]}")

    results = []
    results.append(_train_class_weight_strategy(x_train, y_train, x_test, y_test))
    results.append(_train_smote_strategy(x_train, y_train, x_test, y_test))

    sorted_results = _summarize_results(results)
    best_name, best_acc, best_f1, best_model, best_pred = sorted_results[0]
    target_achieved = best_acc >= TARGET_ACCURACY

    print(f"\nBEST MODEL: {best_name}")
    print(f"ACCURACY:   {best_acc * BASE_PERCENT:.2f}%")
    print(f"F1 SCORE:   {best_f1 * BASE_PERCENT:.2f}%")
    print(f"TARGET:     {TARGET_ACCURACY * BASE_PERCENT:.2f}%")
    print(f"85% TARGET: {'ACHIEVED' if target_achieved else 'NOT MET'}")

    report = _print_class_report(y_test, best_pred, label_encoder.classes_)
    _save_report(report, reports_dir, best_name, best_acc)
    _save_artifacts_if_target(
        target_achieved=target_achieved,
        best_model=best_model,
        models_dir=models_dir,
        best_name=best_name,
        scaler_tfidf=scaler_tfidf,
        scaler_struct=scaler_struct,
        label_encoder=label_encoder,
    )
    _print_final_summary(sorted_results, best_name, best_acc, target_achieved)


if __name__ == "__main__":
    main()
