"""The scoring rule shared by every method the paper proposes.

One rule runs through ZEN, FOCUS and the raw-feature kNN baseline: a test
sample is scored by its mean Euclidean distance to its ``k`` nearest reference
samples, in whatever representation it is handed.

Three properties matter and are implemented here:

*Context-fit standardization.*  The score scale of each representation is
estimated from the reference set alone: every reference sample gets a
leave-one-out ``k``-nearest-neighbour distance to the other reference samples,
and the mean and standard deviation of those distances become the ``mu`` and
``sigma`` a test distance is standardized by.  Nothing about the test set enters
the standardization, so a single test sample can be scored on its own.

*Soft cleaning* (``lam > 0``).  The leave-one-out distances the standardization
already computes are reused to weight the reference samples themselves.  Each
reference sample ``i`` gets a trust weight ``w_i = clip(exp(-lam * z_i), 1e-3,
1e3)`` from its standardized leave-one-out distance ``z_i``, and every distance
*to* that sample is divided by ``w_i``: an isolated reference sample, which is
the kind an undetected anomaly tends to be, is pushed away rather than deleted.
The reference statistics ``mu`` and ``sigma`` are recomputed from the same
weighted distances, so the test scores stay context-fit.  At ``lam = 0`` every
weight is one and the rule is exactly the plain context-fit kNN score.

*Pooled trust.*  ZEN and FOCUS read the reference set through several
representations (six members, four blocks each).  The isolation of a reference
sample is a property of the sample, not of the representation, so the
standardized leave-one-out distances of the same sample are averaged over every
representation before the weight is formed (``loo_z`` exposes the per-space
estimate, ``pooled_trust`` pools them), and that one weight vector serves every
representation.  With a single representation this is exactly the per-space
rule.

Distances are Euclidean throughout.  Higher scores always mean more anomalous.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors

DEFAULT_K = 20
WEIGHT_CLIP = (1e-3, 1e3)


def k_effective(k, n_reference):
    """The neighbourhood actually used: ``k`` capped at ``n_reference - 2``.

    The cap leaves a defined neighbourhood on a very small reference set after
    each sample's own zero-distance self-match is dropped.  On the datasets with
    fewer than ``k + 2`` reference rows a large ``k`` therefore saturates rather
    than failing, and the record of a run stores the value actually used.
    """
    return min(k, n_reference - 2)


def loo_self_scores(ctx, k=DEFAULT_K):
    """Leave-one-out kNN distance of every reference sample to the others.

    Returns ``(scores, k_eff)``.
    """
    k_eff = k_effective(k, len(ctx))
    nn = NearestNeighbors(n_neighbors=k_eff + 1, n_jobs=-1).fit(ctx)
    dist, _ = nn.kneighbors(ctx)
    return dist[:, 1:k_eff + 1].mean(axis=1), k_eff


def loo_z(ctx, k=DEFAULT_K):
    """Standardized leave-one-out kNN distance of every reference sample.

    This is the per-representation isolation estimate that ``soft_knn_score``
    builds its weights from; exposing it lets several representations of the
    same reference set pool their estimates before any weight is formed.
    """
    self_scores, _ = loo_self_scores(ctx, k)
    return (self_scores - self_scores.mean()) / (self_scores.std() or 1.0)


def pooled_trust(z_list, lam):
    """Trust weights from an isolation estimate pooled over several representations.

    Each entry of ``z_list`` is a ``loo_z`` vector over the SAME reference
    samples, already standardized within its own representation, so their mean
    is on a common scale; the mean is re-standardized so that ``lam`` keeps its
    meaning.  With a single entry this is exactly the weight vector
    ``soft_knn_score`` builds on its own.
    """
    z = np.mean(np.stack([np.asarray(v, dtype=np.float64) for v in z_list]), axis=0)
    z = (z - z.mean()) / (z.std() or 1.0)
    return np.clip(np.exp(-lam * z), *WEIGHT_CLIP)


def z_from_ctx_test(ctx, test, k=DEFAULT_K):
    """Plain context-fit standardized kNN score of every test sample.

    ``mu`` and ``sigma`` come from the reference set's own leave-one-out
    distances; a degenerate ``sigma`` of zero is replaced by 1.0 rather than
    producing infinities.  This is the raw-feature kNN baseline when ``ctx`` and
    ``test`` are the scaled features, and it is ``soft_knn_score`` at
    ``lam = 0``.
    """
    self_scores, k_eff = loo_self_scores(ctx, k)
    mu, sigma = self_scores.mean(), self_scores.std()
    sigma = sigma if sigma > 0 else 1.0
    nn = NearestNeighbors(n_neighbors=k_eff, n_jobs=-1).fit(ctx)
    dist_test, _ = nn.kneighbors(test)
    return (dist_test.mean(axis=1) - mu) / sigma


def soft_knn_score(ctx, test, k=DEFAULT_K, lam=0.0, weights=None):
    """Soft-cleaned, context-fit standardized kNN score of every test sample.

    One neighbour query at ``k_eff + 1`` serves both the reference rows (whose
    first neighbour is their own zero-distance self-match, dropped) and the test
    rows (whose first ``k_eff`` neighbours are used).  ``kneighbors`` returns
    neighbours sorted by distance, so this is exact.

    Args:
        ctx: ``(n_reference, d)`` reference representation.
        test: ``(n_test, d)`` test representation.
        k: neighbour count before the cap.
        lam: soft-cleaning strength; ``0`` disables it.
        weights: optional trust weights, one per reference sample (for example
            from ``pooled_trust``).  When given they replace the weights this
            representation would build on its own; ``lam`` is then only used
            to detect the plain rule.

    Returns:
        one score per test sample, higher meaning more anomalous, standardized
        by reference-set statistics only.
    """
    n = len(ctx)
    k_eff = k_effective(k, n)
    nn = NearestNeighbors(n_neighbors=k_eff + 1, n_jobs=-1).fit(ctx)
    d_self, i_self = nn.kneighbors(ctx)
    d_test, i_test = nn.kneighbors(test)
    loo = d_self[:, 1:k_eff + 1].mean(axis=1)
    if lam == 0.0 and weights is None:
        mu, sigma = loo.mean(), loo.std() or 1.0
        return (d_test[:, :k_eff].mean(axis=1) - mu) / sigma
    if weights is None:
        z_loo = (loo - loo.mean()) / (loo.std() or 1.0)
        w = np.clip(np.exp(-lam * z_loo), *WEIGHT_CLIP)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (n,):
            raise ValueError(f"weights must have one entry per reference sample ({n}), got {w.shape}")
    ref = (d_self[:, 1:k_eff + 1] / w[i_self[:, 1:k_eff + 1]]).mean(axis=1)
    mu, sigma = ref.mean(), ref.std() or 1.0
    return ((d_test[:, :k_eff] / w[i_test[:, :k_eff]]).mean(axis=1) - mu) / sigma


def multi_block_score(ctx_by_block, test_by_block, k=DEFAULT_K, lam=0.0, weights=None):
    """The per-member ZEN / FOCUS score: standardize per block, then average.

    Args:
        ctx_by_block: mapping ``block index -> (n_reference, d)`` embeddings.
        test_by_block: mapping ``block index -> (n_test, d)`` embeddings, same
            block indices.
        k: neighbour count.
        lam: soft-cleaning strength, shared by every block.
        weights: optional pooled trust weights shared by every block.

    Returns:
        one score per test sample, higher meaning more anomalous.
    """
    blocks = sorted(ctx_by_block)
    if blocks != sorted(test_by_block):
        raise ValueError("context and test embeddings cover different blocks")
    per_block = [soft_knn_score(np.asarray(ctx_by_block[b], dtype=np.float32),
                                np.asarray(test_by_block[b], dtype=np.float32), k, lam,
                                weights=weights)
                 for b in blocks]
    return np.mean(per_block, axis=0)


def combine_members(bag_scores, full_score, alpha=0.5):
    """Combine the column-bagged members with the full-column member.

    ``alpha`` weights the mean of the bagged members' scores against the score
    of the member that reads every column, so that the full-column member is
    not outvoted five to one.  Every input is already context-fit standardized
    per block, so no rescaling is applied and a single test sample can still be
    scored on its own.
    """
    bag = np.mean([np.asarray(s, dtype=np.float64) for s in bag_scores], axis=0)
    return alpha * bag + (1.0 - alpha) * np.asarray(full_score, dtype=np.float64)
