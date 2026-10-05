"""uTabPFN: the official unsupervised TabPFN extension, used as a density estimator.

The frozen model as a plug-in scorer, through
``tabpfn_extensions.unsupervised.TabPFNUnsupervisedModel``.  Mechanism:

  1. ``fit(X_train)`` only stores the context; no labels are used.
  2. ``.outliers(X_test, n_permutations=10)`` estimates each test sample's
     density through the chain rule ``P(x) = prod_i P(x_i | x_<i)``, each
     conditional being a TabPFN classifier prediction for an inferred
     categorical column or a TabPFN regressor prediction for a numeric one,
     averaged over ten random feature orderings.
  3. It returns ``log(AM(densities))``, where *lower* values indicate more likely
     outliers.  This repository's convention is higher = more anomalous, so the
     score returned here is the negation of that output.  The test suite checks
     the orientation on synthetic data.

That per-feature construction is also what makes the method infeasible on the
three widest datasets: it needs one conditional TabPFN fit per raw feature per
permutation, so its runtime scales directly with the feature count.  On those
three it is not run, and its aggregates therefore cover 44 of the 47 datasets,
marked wherever they appear in the paper.  It is dropped rather than
column-capped, so every uTabPFN number comes from the full construction.

Determinism.  The permutation draw inside ``outliers()`` uses Python's global
``random`` module and is not seeded by the library, so it is seeded explicitly
here before every call; the classifier and regressor take their own matching
``random_state``.  The pretrained model's forward pass is not bit-deterministic
on GPU, so repeated calls can still differ slightly; the determinism test uses a
matching tolerance.

Constant columns are dropped before fitting.  Several datasets carry columns
that are constant within the reference set, and the chain-rule conditioning can
leave a sub-model looking only at that constant subset, which the library cannot
predict from.  A zero-variance column carries no information to condition on, so
removing it does not change what is modelled.  A reference set that is constant
in every column raises instead of returning a meaningless score.

A few test samples can produce a raw log-density of negative infinity, which
negates to positive infinity here.  The ranking is still well defined, but AUROC
rejects non-finite input, so ``_clip_infinities`` maps the infinities to just
past the finite range of the batch, preserving strict rank order rather than
dropping or imputing the sample.
"""

import random

import numpy as np
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel

N_PERMUTATIONS = 10


def run_utabpfn(X_train, X_test, seed, n_permutations=N_PERMUTATIONS):
    """Fit uTabPFN on X_train, return anomaly scores for X_test (higher = more anomalous)."""
    random.seed(seed)

    keep_cols = X_train.std(axis=0) > 0
    if not keep_cols.any():
        raise ValueError(
            "uTabPFN: X_train is constant in every column -- nothing to model."
        )
    X_train = X_train[:, keep_cols]
    X_test = X_test[:, keep_cols]

    clf = TabPFNClassifier(random_state=seed)
    reg = TabPFNRegressor(random_state=seed)
    model = TabPFNUnsupervisedModel(tabpfn_clf=clf, tabpfn_reg=reg)
    model.fit(X_train)

    log_density = model.outliers(X_test, n_permutations=n_permutations)
    scores = -log_density.detach().cpu().numpy()
    scores = np.asarray(scores, dtype=np.float64)
    return _clip_infinities(scores)


def _clip_infinities(scores):
    """A raw log-density of -inf (essentially zero probability under the chain-rule
    estimate -- a real, coherent "maximally anomalous" result, not a computational error)
    negates to +inf here, which sklearn's roc_auc_score rejects outright even though the
    ranking itself is well-defined (infinity is unambiguously the max). Clips +-inf to just
    past the finite range in this batch, preserving strict rank order, rather than leaving
    true infinity or silently dropping/imputing the point."""
    finite = np.isfinite(scores)
    if finite.all():
        return scores
    if not finite.any():
        return np.zeros_like(scores)
    finite_vals = scores[finite]
    margin = max(1.0, finite_vals.max() - finite_vals.min())
    out = scores.copy()
    out[np.isposinf(scores)] = finite_vals.max() + margin
    out[np.isneginf(scores)] = finite_vals.min() - margin
    out[np.isnan(scores)] = finite_vals.mean()
    return out
