"""Checks on the scoring rule shared by ZEN, FOCUS and the raw-feature kNN baseline.

These are the properties the paper relies on: the score is a mean kNN distance,
its standardization uses only the reference set, soft cleaning at lam = 0 is the
plain rule, soft cleaning down-weights isolated reference samples without
deleting them, and the member combination is the stated arithmetic.
"""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from adtabpfn.methods import readout


def _synthetic(n_ref=200, n_normal=50, n_anom=20, d=5, seed=0):
    rng = np.random.default_rng(seed)
    ref = rng.normal(0, 1, size=(n_ref, d))
    test = np.vstack([rng.normal(0, 1, size=(n_normal, d)),
                      rng.normal(9, 1, size=(n_anom, d))])
    y = np.array([0] * n_normal + [1] * n_anom)
    return ref, test, y


def _soft_reference(ctx, test, k, lam):
    """Independent, two-query implementation of the soft-cleaned readout.

    Written from the paper's description rather than from ``soft_knn_score``:
    a separate neighbour index for the test rows, explicit weights, explicit
    reference statistics.
    """
    k_eff = min(k, len(ctx) - 2)
    nn_self = NearestNeighbors(n_neighbors=k_eff + 1).fit(ctx)
    d_self, i_self = nn_self.kneighbors(ctx)
    loo = d_self[:, 1:].mean(axis=1)
    z = (loo - loo.mean()) / (loo.std() or 1.0)
    w = np.clip(np.exp(-lam * z), 1e-3, 1e3)
    ref = np.array([np.mean([d_self[i, j] / w[i_self[i, j]] for j in range(1, k_eff + 1)])
                    for i in range(len(ctx))])
    mu, sd = ref.mean(), ref.std() or 1.0
    nn_test = NearestNeighbors(n_neighbors=k_eff).fit(ctx)
    d_test, i_test = nn_test.kneighbors(test)
    s = np.array([np.mean([d_test[t, j] / w[i_test[t, j]] for j in range(k_eff)])
                  for t in range(len(test))])
    return (s - mu) / sd


def test_orientation():
    """Well-separated outliers must score higher than normals."""
    ref, test, y = _synthetic()
    assert roc_auc_score(y, readout.z_from_ctx_test(ref, test, k=20)) > 0.95
    assert roc_auc_score(y, readout.soft_knn_score(ref, test, k=20, lam=0.5)) > 0.95


def test_standardization_uses_only_the_reference_set():
    """Adding more test rows must not change the score of the existing ones.

    This is the point-wise property: a test sample can be scored on its own,
    because mu, sigma and the trust weights come from the reference set alone.
    """
    ref, test, _ = _synthetic()
    for lam in (0.0, 0.5):
        a = readout.soft_knn_score(ref, test[:30], k=20, lam=lam)
        b = readout.soft_knn_score(ref, test, k=20, lam=lam)[:30]
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def test_standardization_is_centred_on_the_reference_set():
    """The reference set's own leave-one-out scores standardize to mean 0, sd 1."""
    ref, _, _ = _synthetic()
    self_scores, _ = readout.loo_self_scores(ref, k=20)
    z = (self_scores - self_scores.mean()) / self_scores.std()
    assert abs(z.mean()) < 1e-9
    assert abs(z.std() - 1.0) < 1e-9


def test_soft_cleaning_at_zero_is_the_plain_rule():
    ref, test, _ = _synthetic()
    for k in (2, 20, 100):
        np.testing.assert_allclose(readout.soft_knn_score(ref, test, k=k, lam=0.0),
                                   readout.z_from_ctx_test(ref, test, k=k),
                                   rtol=0, atol=1e-12)


@pytest.mark.parametrize("k", [3, 20, 100, 1000])
@pytest.mark.parametrize("lam", [0.25, 0.5, 1.0])
def test_soft_cleaning_matches_an_independent_implementation(k, lam):
    """One neighbour query serving both sides must equal the two-query version,
    including where k exceeds the reference-set size and is capped."""
    ref, test, _ = _synthetic(n_ref=120)
    np.testing.assert_allclose(readout.soft_knn_score(ref, test, k=k, lam=lam),
                               _soft_reference(ref, test, k, lam), rtol=0, atol=1e-10)


def test_k_is_capped_at_reference_size_minus_two():
    ref, test, _ = _synthetic(n_ref=30)
    assert readout.k_effective(100, len(ref)) == 28
    np.testing.assert_allclose(readout.soft_knn_score(ref, test, k=100, lam=0.5),
                               readout.soft_knn_score(ref, test, k=28, lam=0.5),
                               rtol=0, atol=1e-12)


def test_soft_cleaning_down_weights_isolated_reference_samples():
    """An isolated reference sample must count for less, not be deleted: a test
    sample sitting on top of it still gets a finite score that is higher than
    the plain rule's, since the distance to that neighbour is divided by w < 1."""
    rng = np.random.default_rng(0)
    ref = np.vstack([rng.normal(0, 1, size=(199, 5)), np.full((1, 5), 12.0)])
    test = np.full((1, 5), 12.0) + 0.01
    plain = readout.soft_knn_score(ref, test, k=20, lam=0.0)[0]
    soft = readout.soft_knn_score(ref, test, k=20, lam=1.0)[0]
    assert np.isfinite(soft)
    assert soft > plain


def test_soft_cleaning_helps_when_the_reference_set_is_contaminated():
    """Down-weighting the most distant reference samples should recover accuracy
    lost to contamination, which is the mechanism the readout relies on."""
    rng = np.random.default_rng(0)
    ref = np.vstack([rng.normal(0, 1, size=(180, 5)), rng.normal(9, 1, size=(20, 5))])
    test = np.vstack([rng.normal(0, 1, size=(50, 5)), rng.normal(9, 1, size=(20, 5))])
    y = np.array([0] * 50 + [1] * 20)
    plain = roc_auc_score(y, readout.soft_knn_score(ref, test, k=20, lam=0.0))
    soft = roc_auc_score(y, readout.soft_knn_score(ref, test, k=20, lam=0.5))
    assert soft > plain


def test_multi_block_average_matches_a_hand_computed_mean():
    ref, test, _ = _synthetic()
    blocks = {20: ref, 21: ref + 0.1, 22: ref - 0.1, 23: ref * 1.01}
    tests = {20: test, 21: test + 0.1, 22: test - 0.1, 23: test * 1.01}
    got = readout.multi_block_score(blocks, tests, k=20, lam=0.5)
    # multi_block_score reads embeddings as float32, the precision the pipeline
    # produces them in, so the reference computation uses the same dtype.
    expected = np.mean([readout.soft_knn_score(blocks[b].astype(np.float32),
                                               tests[b].astype(np.float32), 20, 0.5)
                        for b in sorted(blocks)], axis=0)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


def test_multi_block_rejects_mismatched_blocks():
    ref, test, _ = _synthetic()
    with pytest.raises(ValueError):
        readout.multi_block_score({20: ref}, {21: test}, k=20)


def test_combine_members_is_the_stated_arithmetic():
    rng = np.random.default_rng(0)
    bags = [rng.normal(size=40) for _ in range(5)]
    full = rng.normal(size=40)
    got = readout.combine_members(bags, full, alpha=0.5)
    np.testing.assert_allclose(got, 0.5 * np.mean(bags, axis=0) + 0.5 * full)
    np.testing.assert_allclose(readout.combine_members(bags, full, alpha=1.0),
                               np.mean(bags, axis=0))
    np.testing.assert_allclose(readout.combine_members(bags, full, alpha=0.0), full)


def test_zero_variance_reference_does_not_produce_infinities():
    """A reference set whose leave-one-out distances are all identical gives a
    zero sigma; the readout must fall back to 1.0 rather than divide by zero."""
    ref = np.zeros((50, 4))
    test = np.vstack([np.zeros((5, 4)), np.ones((5, 4))])
    for lam in (0.0, 0.5):
        assert np.isfinite(readout.soft_knn_score(ref, test, k=20, lam=lam)).all()
