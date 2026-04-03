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
