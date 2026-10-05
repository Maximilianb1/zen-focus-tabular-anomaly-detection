"""Checks on FOCUS's trust weights and weighted center that need no GPU.

The fine-tune itself needs the backbone; what can be pinned here is that the
weights come only from the reference rows, that ``lam = 0`` reproduces the
plain fixed-center fine-tune's inputs, and that isolated rows get less weight.
"""

import numpy as np
import pytest

from adtabpfn.methods.tabpfn_ft import trust_weights

torch = pytest.importorskip("torch")
from adtabpfn.methods.tabpfn_ft import weighted_center   # noqa: E402


def _embeddings(n_normal=190, n_isolated=10, d=16, seed=0):
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(0, 1, size=(n_normal, d)),
                      rng.normal(8, 1, size=(n_isolated, d))]).astype(np.float32)


def test_lambda_zero_gives_unit_weights_and_the_plain_center():
    E0 = _embeddings()
    w, z = trust_weights(E0, 0.0)
    np.testing.assert_array_equal(w, np.ones(len(E0)))
    np.testing.assert_array_equal(z, np.zeros(len(E0)))
    c = weighted_center(E0, w, "cpu").numpy()
    np.testing.assert_allclose(c, E0.mean(axis=0), rtol=0, atol=1e-5)


def test_isolated_rows_get_smaller_weights():
    E0 = _embeddings()
    w, z = trust_weights(E0, 0.5)
    assert w[:190].mean() > w[190:].mean()
    assert z[190:].min() > z[:190].max()
    assert w.min() >= 1e-3 and w.max() <= 1e3


def test_weights_are_standardized_over_the_reference_rows_only():
    """The z-scores behind the weights average to zero over the reference set,
    and nothing else enters: the function has no test-set argument."""
    E0 = _embeddings()
    _, z = trust_weights(E0, 0.5)
    assert abs(z.mean()) < 1e-6
    assert abs(z.std() - 1.0) < 1e-6


def test_weighted_center_moves_toward_the_well_supported_rows():
    E0 = _embeddings()
    w, _ = trust_weights(E0, 0.5)
    plain = E0.mean(axis=0)
    weighted = weighted_center(E0, w, "cpu").numpy()
    normal_mean = E0[:190].mean(axis=0)
    assert np.linalg.norm(weighted - normal_mean) < np.linalg.norm(plain - normal_mean)


def test_neighbour_count_is_capped_on_tiny_reference_sets():
    E0 = _embeddings(n_normal=8, n_isolated=2)
    w, _ = trust_weights(E0, 0.5, k=20)
    assert w.shape == (10,) and np.isfinite(w).all()
