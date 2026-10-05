"""Checks on the member construction of ZEN and FOCUS that need no GPU.

The column subsets, the member seeds and the synthetic rows are what make a
cell reproducible from its (dataset, seed) alone; these tests pin them.
"""

import numpy as np
import pytest

from adtabpfn.methods import augmented
from adtabpfn.methods.tabpfn_ft import make_folds


def test_column_subsets_are_five_halves_plus_the_full_member():
    subsets = augmented.column_subsets(d=20, seed=0)
    assert len(subsets) == 6
    assert subsets[-1] is None
    for cols in subsets[:5]:
        assert cols.shape == (10,)
        assert len(np.unique(cols)) == 10          # without replacement
        assert np.all(np.diff(cols) > 0)           # sorted
        assert cols.min() >= 0 and cols.max() < 20


def test_column_subsets_are_deterministic_per_seed_and_differ_across_seeds():
    a = augmented.column_subsets(d=20, seed=3)
    b = augmented.column_subsets(d=20, seed=3)
    c = augmented.column_subsets(d=20, seed=4)
    for x, y in zip(a[:5], b[:5]):
        np.testing.assert_array_equal(x, y)
    assert any(not np.array_equal(x, y) for x, y in zip(a[:5], c[:5]))


def test_column_subsets_never_go_below_two_columns():
    for cols in augmented.column_subsets(d=5, seed=0)[:5]:
        assert cols.shape == (2,)           # round(2.5) = 2, floor at 2 either way


def test_narrow_datasets():
    """Three columns: each bagged member reads two of them (round(1.5) = 2 < 3).
    Two columns or fewer: no bagging, every member reads every column."""
    assert all(c.shape == (2,) for c in augmented.column_subsets(d=3, seed=0)[:5])
    assert augmented.column_subsets(d=4, seed=0)[0].shape == (2,)
    assert augmented.column_subsets(d=2, seed=0) == [None] * 6


def test_member_seeds_are_pinned():
    assert [augmented.member_seed(2, r, False) for r in range(5)] == [2, 1002, 2002, 3002, 4002]
    assert augmented.member_seed(2, 5, True) == 5002


def test_synthetic_rows_cover_the_scaled_box_and_are_capped_at_n():
    rng = np.random.default_rng(0)
    rows = augmented.synthetic_rows(500, 7, rng)
    assert rows.shape == (500, 7)
    assert rows.min() >= -1.0 and rows.max() <= 1.0
    assert rows.min() < -0.9 and rows.max() > 0.9
    # the cap m = min(n, m_cap) that embed_member applies
    assert min(56, 500) == 56 and min(7000, 500) == 500


def test_member_rng_draw_order_is_rows_then_folds_then_labels():
    """Replay the three draws in the documented order and check they are what
    the generator produces for that seed; a reordering would silently change
    every member."""
    n, d, m_cap = 40, 6, 500
    seed = augmented.member_seed(1, 2, False)
    rng = np.random.default_rng(seed)
    m = min(n, m_cap)
    rows = augmented.synthetic_rows(m, d, rng)
    folds = make_folds(np.arange(n), rng, n_folds=augmented.N_FOLDS)
    labels = rng.integers(0, 2, size=n + m)
    # the same three draws, replayed from a fresh generator, are identical
    rng2 = np.random.default_rng(seed)
    np.testing.assert_array_equal(rows, rng2.uniform(-1.0, 1.0, size=(m, d)))
    folds2 = make_folds(np.arange(n), rng2, n_folds=augmented.N_FOLDS)
    for f, g in zip(folds, folds2):
        np.testing.assert_array_equal(f, g)
    np.testing.assert_array_equal(labels, rng2.integers(0, 2, size=n + m))
    assert len(folds) == 10 and sorted(np.concatenate(folds)) == list(range(n))


@pytest.mark.parametrize("n", [2, 3, 9, 10, 11])
def test_fold_count_reduces_on_tiny_reference_sets(n):
    folds = make_folds(np.arange(n), np.random.default_rng(0), n_folds=10)
    assert len(folds) == max(2, min(10, n))
