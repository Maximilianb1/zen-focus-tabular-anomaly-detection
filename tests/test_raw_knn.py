"""Checks on unstandardized kNN distance scoring."""

from pathlib import Path

import numpy as np
import pytest

from conftest import require
from sklearn.metrics import roc_auc_score

from adtabpfn.data.loader import get_split
from adtabpfn.methods.raw_knn import run_raw_knn, DEFAULT_KS

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "Classical"


def _synthetic(n_normal=200, n_outlier=20, seed=0):
    rng = np.random.default_rng(seed)
    X_train = rng.normal(0, 1, size=(n_normal, 5))
    X_test = np.vstack([
        rng.normal(0, 1, size=(50, 5)),
        rng.normal(9, 1, size=(n_outlier, 5)),
    ])
    y_test = np.array([0] * 50 + [1] * n_outlier)
    return X_train, X_test, y_test


def test_shapes_and_keys():
    X_train, X_test, _ = _synthetic()
    scores = run_raw_knn(X_train, X_test)
    assert set(scores.keys()) == set(DEFAULT_KS)
    for k, s in scores.items():
        assert s.shape == (X_test.shape[0],)
        assert np.isfinite(s).all()
        assert (s >= 0).all()


def test_determinism():
    X_train, X_test, _ = _synthetic()
    a = run_raw_knn(X_train, X_test)
    b = run_raw_knn(X_train, X_test)
    for k in DEFAULT_KS:
        np.testing.assert_array_equal(a[k], b[k])


def test_orientation_on_synthetic_outliers():
    """Well-separated synthetic outliers must score higher than normals, at every k."""
    X_train, X_test, y_test = _synthetic()
    scores = run_raw_knn(X_train, X_test)
    for k, s in scores.items():
        auc = roc_auc_score(y_test, s)
        assert auc > 0.95, f"k={k}: AUROC {auc:.3f} -- expected near-perfect separation"


def test_k_caps_when_context_smaller_than_k():
    X_train = np.random.default_rng(0).normal(size=(3, 4))
    X_test = np.random.default_rng(1).normal(size=(5, 4))
    scores = run_raw_knn(X_train, X_test, ks=(2, 3, 5, 10, 20))
    # k=5, k=10, k=20 all collapse to the same "distance to all 3 context rows" score
    np.testing.assert_array_equal(scores[5], scores[10])
    np.testing.assert_array_equal(scores[10], scores[20])


@pytest.mark.parametrize("dataset", ["14_glass", "6_cardio", "29_Pima"])
@pytest.mark.parametrize("regime", ["clean", "noisy"])
def test_runs_on_real_data(dataset, regime):
    split = get_split(dataset, seed=0, regime=regime, data_dir=DATA_DIR)
    scores = run_raw_knn(split["X_train"], split["X_test"])
    for k, s in scores.items():
        assert s.shape == (split["X_test"].shape[0],)
        assert np.isfinite(s).all()


def test_orientation_on_real_labeled_data():
    require("14_glass")
    split = get_split("14_glass", seed=0, regime="clean", data_dir=DATA_DIR)
    scores = run_raw_knn(split["X_train"], split["X_test"])
    for k, s in scores.items():
        auc = roc_auc_score(split["y_test"], s)
        assert auc > 0.5, f"k={k}: AUROC {auc:.3f} -- expected better than chance on glass"
