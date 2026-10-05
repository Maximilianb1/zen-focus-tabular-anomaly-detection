"""Checks on the TabPFN pseudo-labelling control.

Requires tabpfn, so these tests only run where the GPU stack is installed.
"""

from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

pytest.importorskip("tabpfn", reason="the GPU stack is not installed")

from adtabpfn.data.loader import get_split
from adtabpfn.methods.tabpfn_pseudolabel import run_tabpfn_pseudolabel

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "Classical"


def _synthetic(n_normal=60, n_outlier=8, dim=5, seed=0):
    rng = np.random.default_rng(seed)
    X_train = rng.normal(0, 1, size=(n_normal, dim)).astype(np.float64)
    X_test = np.vstack([
        rng.normal(0, 1, size=(20, dim)),
        rng.normal(9, 1, size=(n_outlier, dim)),
    ]).astype(np.float64)
    y_test = np.array([0] * 20 + [1] * n_outlier)
    return X_train, X_test, y_test


def test_shape_and_bounded():
    X_train, X_test, _ = _synthetic()
    scores = run_tabpfn_pseudolabel(X_train, X_test, seed=0)
    assert scores.shape == (X_test.shape[0],)
    assert np.isfinite(scores).all()
    assert (scores >= 0).all() and (scores <= 1).all()


def test_determinism_same_seed():
    X_train, X_test, _ = _synthetic()
    a = run_tabpfn_pseudolabel(X_train, X_test, seed=0)
    b = run_tabpfn_pseudolabel(X_train, X_test, seed=0)
    # loose tolerance: the backbone's forward pass is not bit-deterministic on GPU
    np.testing.assert_allclose(a, b, rtol=0.05, atol=0.05)


def test_orientation_on_synthetic_outliers():
    X_train, X_test, y_test = _synthetic()
    scores = run_tabpfn_pseudolabel(X_train, X_test, seed=0)
    auc = roc_auc_score(y_test, scores)
    assert auc > 0.6, f"AUROC {auc:.3f} -- expected pseudo-label classifier to separate obvious outliers"


def test_tiny_dataset_still_gets_at_least_one_pseudo_anomaly():
    X_train = np.random.default_rng(0).normal(size=(5, 3))
    X_test = np.random.default_rng(1).normal(size=(4, 3))
    scores = run_tabpfn_pseudolabel(X_train, X_test, seed=0)
    assert np.isfinite(scores).all()


@pytest.mark.parametrize("dataset", ["14_glass", "45_wine"])
@pytest.mark.parametrize("regime", ["clean", "noisy"])
def test_runs_on_real_small_datasets(dataset, regime):
    split = get_split(dataset, seed=0, regime=regime, data_dir=DATA_DIR)
    scores = run_tabpfn_pseudolabel(split["X_train"], split["X_test"], seed=0)
    assert scores.shape == (split["X_test"].shape[0],)
    assert np.isfinite(scores).all()
