"""Tests for training script helper functions and import safety."""

import importlib

import joblib
import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import HistGradientBoostingClassifier


def _raise_on_call(name: str):
    def _raise(*_args, **_kwargs):
        raise AssertionError(f"{name} called on import")

    return _raise


def _guard_training_side_effects(monkeypatch):
    monkeypatch.setattr(pd, "read_csv", _raise_on_call("pd.read_csv"))
    monkeypatch.setattr(np, "load", _raise_on_call("np.load"))
    monkeypatch.setattr(joblib, "dump", _raise_on_call("joblib.dump"))
    monkeypatch.setattr(
        "sklearn.model_selection.train_test_split",
        _raise_on_call("train_test_split"),
    )
    monkeypatch.setattr(
        HistGradientBoostingClassifier,
        "fit",
        _raise_on_call("HistGradientBoostingClassifier.fit"),
    )
    monkeypatch.setattr(SMOTE, "fit_resample", _raise_on_call("SMOTE.fit_resample"))


def test_optimized_train_import_does_not_execute(monkeypatch):
    """Importing optimized_train should not run training."""
    _guard_training_side_effects(monkeypatch)
    import scripts.optimized_train as optimized_train

    importlib.reload(optimized_train)


def test_simplified_train_import_does_not_execute(monkeypatch):
    """Importing simplified_train should not run training."""
    _guard_training_side_effects(monkeypatch)
    import scripts.simplified_train as simplified_train

    importlib.reload(simplified_train)


def test_optimized_load_paths_returns_repo_paths():
    """Helper should return repo-relative directories."""
    import scripts.optimized_train as optimized_train

    cache_dir, models_dir, reports_dir, data_path = optimized_train._load_paths()
    base_dir = optimized_train.Path(optimized_train.__file__).resolve().parent.parent

    assert cache_dir == base_dir / "models" / "cache"
    assert models_dir == base_dir / "models"
    assert reports_dir == base_dir / "reports"
    assert data_path == base_dir / "data" / "resumes_final.csv"


def test_build_feature_matrix_shapes():
    """Helper should return stacked feature matrix and scalers."""
    import scripts.optimized_train as optimized_train

    emb = np.zeros((2, 3))
    tfidf = np.ones((2, 2))
    struct = np.ones((2, 1))

    features, scaler_tfidf, scaler_struct = optimized_train._build_feature_matrix(
        emb,
        tfidf,
        struct,
    )

    assert features.shape == (2, 6)
    assert hasattr(scaler_tfidf, "fit")
    assert hasattr(scaler_struct, "fit")


def test_optimized_split_data_shapes():
    """Split helper should preserve row counts."""
    import scripts.optimized_train as optimized_train

    features = np.zeros((10, 4))
    labels = np.arange(10)

    x_train, x_test, y_train, y_test = optimized_train._split_data(features, labels)
    x_train_two, x_test_two, y_train_two, y_test_two = optimized_train._split_data(
        features,
        labels,
    )

    assert x_train.shape[0] + x_test.shape[0] == 10
    assert y_train.shape[0] + y_test.shape[0] == 10
    assert np.unique(np.concatenate([y_train, y_test])).size == labels.size
    assert np.array_equal(x_train, x_train_two)
    assert np.array_equal(x_test, x_test_two)
    assert np.array_equal(y_train, y_train_two)
    assert np.array_equal(y_test, y_test_two)
