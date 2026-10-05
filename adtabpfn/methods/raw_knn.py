"""Unstandardized kNN distance scoring, used as a building block.

``run_raw_knn`` returns the plain mean distance to the ``k`` nearest reference
rows for several values of ``k`` at once.  It is used internally by the
embedding scorer.

The paper's **raw-feature kNN baseline** is not this function on its own: it is
this distance at ``k=20`` in the MinMax-scaled feature space, context-fit
standardized.  ``adtabpfn.methods.readout.z_from_ctx_test(X_train, X_test, k=20)``
is that baseline, and is what ``scripts/run_focus.py`` calls.  Standardization
lives in one place so the baseline and the embedding readouts run through
identical code.

Higher scores mean more anomalous, the convention everywhere in this repository.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors

DEFAULT_KS = (2, 3, 5, 10, 20)


def run_raw_knn(X_train, X_test, ks=DEFAULT_KS):
    """Mean distance to the ``k`` nearest rows of ``X_train``, for each ``k``.

    Returns ``{k: scores}`` with ``scores.shape == (X_test.shape[0],)``.

    A ``k`` larger than the number of reference rows is capped to that count;
    the returned dict still carries an entry under the original ``k`` so callers
    need no special case, but on a very small reference set several of the
    larger ``k`` values collapse onto the same neighbour set.
    """
    n_context = X_train.shape[0]
    max_k = min(max(ks), n_context)
    nn = NearestNeighbors(n_neighbors=max_k).fit(X_train)
    dists, _ = nn.kneighbors(X_test)

    scores = {}
    for k in ks:
        k_eff = min(k, n_context)
        scores[k] = dists[:, :k_eff].mean(axis=1)
    return scores

