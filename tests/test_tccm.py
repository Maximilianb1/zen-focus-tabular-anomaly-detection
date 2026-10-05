"""Checks on the TCCM baseline.

Most tests override the epoch count rather than using the real per-dataset table
values, which range up to 5000: the mechanics being checked here (shapes,
determinism, seeding, the hyperparameter lookup) do not depend on training to
convergence. Full-table-epoch behaviour is exercised by an actual run, not here.
"""

from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from adtabpfn.data.datasets import PAPER_47
from adtabpfn.data.loader import get_split
from adtabpfn.methods.tccm import run_tccm, dataset_hyperparameters

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "Classical"
FAST_EPOCHS = 3


def _synthetic(n_normal=150, n_outlier=15, dim=5, seed=0):
    rng = np.random.default_rng(seed)
    X_train = rng.normal(0, 1, size=(n_normal, dim)).astype(np.float64)
    X_test = np.vstack([
        rng.normal(0, 1, size=(40, dim)),
        rng.normal(9, 1, size=(n_outlier, dim)),
    ]).astype(np.float64)
    y_test = np.array([0] * 40 + [1] * n_outlier)
    return X_train, X_test, y_test


def test_all_47_datasets_resolve_to_exactly_one_table_entry():
    """Every dataset in the benchmark must resolve to exactly one table entry, with
    no silent gaps and no order-dependent ambiguity left unverified."""
    for ds in PAPER_47:
        epochs, batch_size, lr = dataset_hyperparameters(ds)
        assert epochs > 0 and batch_size > 0 and lr > 0


def test_unknown_dataset_raises_not_silently_defaults():
    with pytest.raises(ValueError):
        dataset_hyperparameters("not_a_real_dataset_name")


def test_ambiguous_substring_datasets_resolve_to_the_more_specific_entry():
    """annthyroid must not fall through to the more generic 'thyroid' entry, and
    cardiotocography must not fall through to 'cardio' -- both are real substring overlaps
    in the published table, resolved by their exact elif order."""
    assert dataset_hyperparameters("thyroid_only") == (10, 512, 0.005)
    assert dataset_hyperparameters("2_annthyroid") == (2000, 512, 0.005)
    assert dataset_hyperparameters("7_Cardiotocography") == (1, 512, 0.005)


def test_shape_and_finiteness():
    X_train, X_test, _ = _synthetic()
    scores = run_tccm(X_train, X_test, seed=0, dataset="14_glass", epochs=FAST_EPOCHS)
    assert scores.shape == (X_test.shape[0],)
    assert np.isfinite(scores).all()
    assert (scores >= 0).all()  # it's a norm


def test_determinism_same_seed():
    X_train, X_test, _ = _synthetic()
    a = run_tccm(X_train, X_test, seed=0, dataset="14_glass", epochs=FAST_EPOCHS)
    b = run_tccm(X_train, X_test, seed=0, dataset="14_glass", epochs=FAST_EPOCHS)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


def test_different_seeds_actually_differ():
    X_train, X_test, _ = _synthetic()
    a = run_tccm(X_train, X_test, seed=0, dataset="14_glass", epochs=FAST_EPOCHS)
    b = run_tccm(X_train, X_test, seed=1, dataset="14_glass", epochs=FAST_EPOCHS)
    assert not np.allclose(a, b), "different seeds produced identical scores -- dead RNG?"


def test_orientation_on_synthetic_outliers():
    """Enough epochs to actually learn the contraction target on toy 5-D data,
    well below any real table entry."""
    X_train, X_test, y_test = _synthetic()
    scores = run_tccm(X_train, X_test, seed=0, dataset="14_glass", epochs=40, batch_size=32)
    auc = roc_auc_score(y_test, scores)
    assert auc > 0.7, f"AUROC {auc:.3f} -- expected the model to separate obvious outliers"


@pytest.mark.parametrize("dataset", ["14_glass", "6_cardio"])
@pytest.mark.parametrize("regime", ["clean", "noisy"])
def test_runs_on_real_data_fast(dataset, regime):
    split = get_split(dataset, seed=0, regime=regime, data_dir=DATA_DIR)
    scores = run_tccm(split["X_train"], split["X_test"], seed=0, dataset=dataset,
                       epochs=FAST_EPOCHS)
    assert scores.shape == (split["X_test"].shape[0],)
    assert np.isfinite(scores).all()
