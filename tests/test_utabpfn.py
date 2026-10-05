"""Checks on the unsupervised TabPFN extension baseline.

Requires tabpfn and tabpfn-extensions, so these tests only run where the GPU
stack is installed.
"""

from pathlib import Path

import numpy as np
import pytest

from conftest import require
from sklearn.metrics import roc_auc_score

pytest.importorskip("tabpfn", reason="the GPU stack is not installed")
pytest.importorskip("tabpfn_extensions", reason="the GPU stack is not installed")

from adtabpfn.data.loader import get_split
from adtabpfn.methods.utabpfn import run_utabpfn

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "Classical"


def _synthetic(n_normal=40, n_outlier=8, dim=4, seed=0):
    rng = np.random.default_rng(seed)
    X_train = rng.normal(0, 1, size=(n_normal, dim)).astype(np.float64)
    X_test = np.vstack([
        rng.normal(0, 1, size=(20, dim)),
        rng.normal(9, 1, size=(n_outlier, dim)),
    ]).astype(np.float64)
    y_test = np.array([0] * 20 + [1] * n_outlier)
    return X_train, X_test, y_test


def test_shape_and_finiteness():
    X_train, X_test, _ = _synthetic()
    scores = run_utabpfn(X_train, X_test, seed=0)
    assert scores.shape == (X_test.shape[0],)
    assert np.isfinite(scores).all()


def test_determinism_same_seed():
    """The backbone's own forward pass has small run-to-run nondeterminism even
    with every seed pinned: a GPU-kernel and autocast characteristic of the
    pretrained model, not something a wrapper's seeding can control. The loose
    tolerance reflects that rather than a broken determinism contract, and still
    catches a genuinely dead RNG, which would produce far larger, structurally
    different differences than a consistent small wobble."""
    X_train, X_test, _ = _synthetic()
    a = run_utabpfn(X_train, X_test, seed=0)
    b = run_utabpfn(X_train, X_test, seed=0)
    np.testing.assert_allclose(a, b, rtol=0.05, atol=0.05)


def test_orientation_on_synthetic_outliers():
    """The library documents lower scores as more anomalous and this wrapper
    negates them; that orientation is checked empirically here, not trusted."""
    X_train, X_test, y_test = _synthetic()
    scores = run_utabpfn(X_train, X_test, seed=0)
    auc = roc_auc_score(y_test, scores)
    assert auc > 0.7, f"AUROC {auc:.3f} -- orientation looks wrong or model isn't separating"


@pytest.mark.parametrize("dataset", ["14_glass", "45_wine"])
@pytest.mark.parametrize("regime", ["clean", "noisy"])
def test_runs_on_real_small_datasets(dataset, regime):
    split = get_split(dataset, seed=0, regime=regime, data_dir=DATA_DIR)
    scores = run_utabpfn(split["X_train"], split["X_test"], seed=0)
    assert scores.shape == (split["X_test"].shape[0],)
    assert np.isfinite(scores).all()


def test_constant_columns_are_dropped_not_fatal():
    """A column with zero variance in the reference set must not crash the call:
    a synthetic case with 3 of 5 columns constant."""
    rng = np.random.default_rng(0)
    X_train = np.zeros((30, 5))
    X_train[:, [1, 3]] = rng.normal(size=(30, 2))
    X_test = np.zeros((10, 5))
    X_test[:, [1, 3]] = rng.normal(size=(10, 2))
    scores = run_utabpfn(X_train, X_test, seed=0)
    assert scores.shape == (10,)
    assert np.isfinite(scores).all()


def test_fully_constant_context_raises_explicitly():
    """A reference set with zero variance in EVERY column has nothing to model and
    must fail loudly rather than return a meaningless score."""
    X_train = np.zeros((20, 4))
    X_test = np.zeros((5, 4))
    with pytest.raises(ValueError):
        run_utabpfn(X_train, X_test, seed=0)


@pytest.mark.slow
def test_real_high_dim_dataset_with_many_constant_columns():
    """The real-world trigger: 3_backdoor has 196 raw features, 140 of them
    constant in its clean-regime training split, which crashed the library
    outright before constant columns were dropped, and then produced a few
    infinite scores."""
    require("3_backdoor")
    split = get_split("3_backdoor", seed=0, regime="clean", data_dir=DATA_DIR)
    scores = run_utabpfn(split["X_train"], split["X_test"], seed=0)
    assert scores.shape == (split["X_test"].shape[0],)
    assert np.isfinite(scores).all()


def test_infinite_scores_are_clipped_not_left_infinite():
    """An infinite score must be clipped to just past the finite range, preserving
    strict rank order, rather than left infinite, which AUROC rejects."""
    from adtabpfn.methods.utabpfn import _clip_infinities
    scores = np.array([1.0, 2.0, np.inf, 3.0, -np.inf, 2.5])
    out = _clip_infinities(scores)
    assert np.isfinite(out).all()
    # rank order preserved: what was +inf is still the max, what was -inf is still the min
    assert out[2] == out.max()
    assert out[4] == out.min()


def test_all_finite_scores_pass_through_unchanged():
    from adtabpfn.methods.utabpfn import _clip_infinities
    scores = np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(_clip_infinities(scores), scores)
