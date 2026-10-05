"""The twelve classical detectors from the ADBench suite, through PyOD.

ADBench benchmarks fourteen PyOD detectors.  DAGMM is no longer available in
current PyOD releases, and PyOD's kNN is replaced by the raw-feature kNN of
``raw_knn.py``: the same detector, scored by the mean distance to its k = 20
nearest neighbours instead of the library default (the distance to the fifth
neighbour), through the same standardized kNN code path as the proposed
methods' readout (Appendix E of the paper).

Each detector is fitted on the reference set and scores the test set through
``decision_function``.  PyOD's convention is already higher = more anomalous,
which matches this repository's convention, so no sign flip is applied.  The test
suite checks the orientation of every detector on real labelled data.

``contamination`` is fixed at 0.1 for every dataset and both regimes, matching
how ADBench instantiates these detectors.  It is never set to a dataset's true
anomaly rate, which would leak label information.  For ten of the twelve
detectors it only sets the binary decision threshold and cannot move a rank-based
metric such as AUROC.  Two exceptions:

  - Isolation Forest's ``contamination`` shifts ``decision_function`` by a
    constant, so the raw score values change but the ranking does not.
  - DeepSVDD's ``contamination`` changes its *training*, most likely through its
    internal validation-based early stopping, so holding it fixed matters more
    for this detector than for the others.

Five of the twelve accept a ``random_state``: Isolation Forest, PCA, CBLOF,
DeepSVDD and LODA.  The remaining seven are deterministic given fixed input.

Two deviations from library defaults, both applied uniformly:

  - ``PCA(n_components=0.95)``.  At the default the detector keeps every
    component and divides the reconstruction error by each component's
    eigenvalue.  On a few (dataset, seed) cells the reference covariance is
    singular, the smallest eigenvalue is exactly zero, and every score becomes
    infinite.  Capping at 95% cumulative explained variance, PyOD's and
    scikit-learn's own convention, is applied uniformly to every dataset, since
    near-zero eigenvalues elsewhere also produce unstable scores without raising
    an error.
  - ``DeepSVDD(n_features=...)``.  The current PyOD release requires the input
    dimension explicitly; it is passed from the reference set's shape.

One caveat: COF has a numerical instability for very well-separated outliers, a
divide-by-zero in its chain-distance computation, and its AUROC on synthetic data
can degrade as separation increases.  It is included because the benchmark suite
includes it; its numbers on datasets with extreme anomalies carry that caveat.
"""

from pyod.models.cblof import CBLOF
from pyod.models.cof import COF
from pyod.models.copod import COPOD
from pyod.models.deep_svdd import DeepSVDD
from pyod.models.ecod import ECOD
from pyod.models.hbos import HBOS
from pyod.models.iforest import IForest
from pyod.models.loda import LODA
from pyod.models.lof import LOF
from pyod.models.ocsvm import OCSVM
from pyod.models.pca import PCA
from pyod.models.sod import SOD

CONTAMINATION = 0.1

_SEEDED = {"IForest", "PCA", "CBLOF", "DeepSVDD", "LODA"}

REGISTRY = {
    "LOF": LOF,
    "IForest": IForest,
    "PCA": PCA,
    "HBOS": HBOS,
    "OCSVM": OCSVM,
    "CBLOF": CBLOF,
    "DeepSVDD": DeepSVDD,
    "ECOD": ECOD,
    "COPOD": COPOD,
    "LODA": LODA,
    "SOD": SOD,
    "COF": COF,
}


def run_baseline(method: str, X_train, X_test, seed: int):
    """Fit ``method`` on the reference set and score the test set.

    Returns continuous scores, higher meaning more anomalous.
    """
    if method not in REGISTRY:
        raise ValueError(f"unknown baseline {method!r}; known: {sorted(REGISTRY)}")
    cls = REGISTRY[method]
    kwargs = {"contamination": CONTAMINATION}
    if method in _SEEDED:
        kwargs["random_state"] = seed
    if method == "DeepSVDD":
        kwargs["n_features"] = X_train.shape[1]
    if method == "PCA":
        kwargs["n_components"] = 0.95
    clf = cls(**kwargs)
    clf.fit(X_train)
    return clf.decision_function(X_test)
