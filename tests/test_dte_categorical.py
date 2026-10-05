"""Checks on the DTE-Categorical baseline.

A reduced epoch count is used everywhere except the orientation check: the real
400 epochs across every dataset and regime would take hours on CPU and are not
needed to validate the mechanics. Full-epoch behaviour is exercised by an actual
run, not here.
"""

from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from adtabpfn.data.loader import get_split
from adtabpfn.methods.dte_categorical import run_dte_categorical

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "Classical"
FAST_EPOCHS = 5


def _synthetic(n_normal=150, n_outlier=15, dim=5, seed=0):
    rng = np.random.default_rng(seed)
    X_train = rng.normal(0, 1, size=(n_normal, dim)).astype(np.float64)
    X_test = np.vstack([
        rng.normal(0, 1, size=(40, dim)),
        rng.normal(9, 1, size=(n_outlier, dim)),
    ]).astype(np.float64)
    y_test = np.array([0] * 40 + [1] * n_outlier)
    return X_train, X_test, y_test


def test_shape_and_finiteness():
    X_train, X_test, _ = _synthetic()
    scores = run_dte_categorical(X_train, X_test, seed=0, epochs=FAST_EPOCHS)
    assert scores.shape == (X_test.shape[0],)
    assert np.isfinite(scores).all()


def test_determinism_same_seed():
    X_train, X_test, _ = _synthetic()
    a = run_dte_categorical(X_train, X_test, seed=0, epochs=FAST_EPOCHS)
    b = run_dte_categorical(X_train, X_test, seed=0, epochs=FAST_EPOCHS)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


def test_different_seeds_actually_differ():
    X_train, X_test, _ = _synthetic()
    a = run_dte_categorical(X_train, X_test, seed=0, epochs=FAST_EPOCHS)
    b = run_dte_categorical(X_train, X_test, seed=1, epochs=FAST_EPOCHS)
    assert not np.allclose(a, b), "different seeds produced identical scores -- dead RNG?"


def test_scores_bounded_by_bin_range():
    """Score = expected bin index, must lie in [0, num_bins-1]."""
    X_train, X_test, _ = _synthetic()
    scores = run_dte_categorical(X_train, X_test, seed=0, epochs=FAST_EPOCHS, num_bins=7)
    assert (scores >= 0).all() and (scores <= 6).all()


def test_orientation_on_synthetic_outliers():
    """Enough epochs to learn something, well below the real 400 but enough for a
    toy 5-D separation."""
    X_train, X_test, y_test = _synthetic()
    scores = run_dte_categorical(X_train, X_test, seed=0, epochs=60)
    auc = roc_auc_score(y_test, scores)
    assert auc > 0.7, f"AUROC {auc:.3f} -- expected the model to separate obvious outliers"


@pytest.mark.parametrize("dataset", ["14_glass", "6_cardio"])
@pytest.mark.parametrize("regime", ["clean", "noisy"])
def test_runs_on_real_data_fast(dataset, regime):
    split = get_split(dataset, seed=0, regime=regime, data_dir=DATA_DIR)
    scores = run_dte_categorical(split["X_train"], split["X_test"], seed=0, epochs=FAST_EPOCHS)
    assert scores.shape == (split["X_test"].shape[0],)
    assert np.isfinite(scores).all()
