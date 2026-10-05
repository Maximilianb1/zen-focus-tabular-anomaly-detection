"""Checks on the pooled trust weights that ZEN and FOCUS share across their members.

The properties the paper relies on: pooling a single representation gives exactly the
per-representation rule (the change nests the old one); passing no weights is
bit-identical to the old scorer; pooling identical representations changes nothing; the
pooled weight depends on the reference set only, so scoring stays point-wise.
"""

import numpy as np
import pytest

from adtabpfn.methods import readout


def _spaces(n_ref=200, n_test=60, d=8, n_spaces=6, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, size=(n_ref, d))
    base[:12] += 6.0                                   # a dozen isolated reference rows
    test = np.vstack([rng.normal(0, 1, size=(n_test - 10, d)), rng.normal(6, 1, size=(10, d))])
    ctxs, tests = [], []
    for j in range(n_spaces):
        R = rng.normal(size=(d, d)) / np.sqrt(d)      # a different linear view per space
        ctxs.append((base @ R).astype(np.float32))
        tests.append((test @ R).astype(np.float32))
    return ctxs, tests


def test_pooling_one_space_nests_the_per_space_rule():
    ctxs, tests = _spaces()
    for lam in (0.25, 0.5, 1.0):
        w = readout.pooled_trust([readout.loo_z(ctxs[0], k=20)], lam)
        a = readout.soft_knn_score(ctxs[0], tests[0], k=20, lam=lam)
        b = readout.soft_knn_score(ctxs[0], tests[0], k=20, lam=lam, weights=w)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def test_no_weights_is_the_old_scorer_bit_for_bit():
    """Reference implementation of the old rule, kept verbatim, must equal the
    scorer when ``weights`` is not given."""
    from sklearn.neighbors import NearestNeighbors
    ctxs, tests = _spaces()
    ctx, test = ctxs[1], tests[1]
    for k, lam in ((20, 0.0), (20, 0.5), (100, 0.5)):
        k_eff = min(k, len(ctx) - 2)
        nn = NearestNeighbors(n_neighbors=k_eff + 1, n_jobs=-1).fit(ctx)
        d_self, i_self = nn.kneighbors(ctx)
        d_test, i_test = nn.kneighbors(test)
        loo = d_self[:, 1:k_eff + 1].mean(axis=1)
        if lam == 0.0:
            mu, sd = loo.mean(), loo.std() or 1.0
            old = (d_test[:, :k_eff].mean(axis=1) - mu) / sd
        else:
            z = (loo - loo.mean()) / (loo.std() or 1.0)
            w = np.clip(np.exp(-lam * z), 1e-3, 1e3)
            ref = (d_self[:, 1:k_eff + 1] / w[i_self[:, 1:k_eff + 1]]).mean(axis=1)
            mu, sd = ref.mean(), ref.std() or 1.0
            old = ((d_test[:, :k_eff] / w[i_test[:, :k_eff]]).mean(axis=1) - mu) / sd
        np.testing.assert_array_equal(readout.soft_knn_score(ctx, test, k=k, lam=lam), old)


def test_pooling_identical_spaces_changes_nothing():
    ctxs, tests = _spaces()
    z = readout.loo_z(ctxs[2], k=20)
    np.testing.assert_allclose(readout.pooled_trust([z, z, z, z], 0.5),
                               readout.pooled_trust([z], 0.5), rtol=0, atol=1e-12)


def test_pooled_weights_are_a_function_of_the_reference_set_only():
    """The pooled weight vector, and therefore the scores, must not change when the
    test set changes: only ``ctx`` enters ``loo_z``."""
    ctxs, tests = _spaces()
    w = readout.pooled_trust([readout.loo_z(c, k=20) for c in ctxs], 0.5)
    a = readout.soft_knn_score(ctxs[0], tests[0][:20], k=20, lam=0.5, weights=w)
    b = readout.soft_knn_score(ctxs[0], tests[0], k=20, lam=0.5, weights=w)[:20]
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
    assert w.shape == (len(ctxs[0]),)
    assert w.min() >= 1e-3 and w.max() <= 1e3


def test_pooled_weights_down_weight_the_isolated_rows_more_reliably():
    """Pooling over views must rank the twelve planted isolated rows at least as well as
    the single-view estimate does, on average over views."""
    ctxs, _ = _spaces()
    zs = [readout.loo_z(c, k=20) for c in ctxs]
    w_pool = readout.pooled_trust(zs, 0.5)
    pooled_rank = np.mean([np.mean(w_pool[:12] < np.median(w_pool))])
    single_rank = np.mean([np.mean(readout.pooled_trust([z], 0.5)[:12] < np.median(readout.pooled_trust([z], 0.5))) for z in zs])
    assert pooled_rank >= single_rank


def test_wrong_weight_length_is_rejected():
    ctxs, tests = _spaces()
    with pytest.raises(ValueError):
        readout.soft_knn_score(ctxs[0], tests[0], k=20, lam=0.5, weights=np.ones(5))


def test_multi_block_passes_the_pooled_weights_through():
    ctxs, tests = _spaces()
    blocks = {20: ctxs[0], 21: ctxs[1], 22: ctxs[2], 23: ctxs[3]}
    tsts = {20: tests[0], 21: tests[1], 22: tests[2], 23: tests[3]}
    w = readout.pooled_trust([readout.loo_z(c, k=20) for c in blocks.values()], 0.5)
    got = readout.multi_block_score(blocks, tsts, k=20, lam=0.5, weights=w)
    expected = np.mean([readout.soft_knn_score(blocks[b], tsts[b], 20, 0.5, weights=w)
                        for b in sorted(blocks)], axis=0)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
