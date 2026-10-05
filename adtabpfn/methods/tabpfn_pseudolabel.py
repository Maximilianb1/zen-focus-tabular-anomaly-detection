"""TabPFN-PseudoLabel: TabPFN used directly as a classifier, with no embeddings.

A control that turns unsupervised anomaly detection into supervised
classification, so that the comparison includes TabPFN's own native output and
not only readouts of its internal representation.

  1. Fit PyOD's PCA reconstruction-error detector on the reference set, with the
     same ``n_components=0.95`` cap the PCA baseline uses.
  2. Flag the 10 percent most outlying reference samples as pseudo-anomalies and
     the rest as pseudo-normal.  The 10 percent is a stated assumption, not a
     measured contamination rate.  In the clean regime it is zero by
     construction, so every pseudo-anomaly there is a false positive; the
     classifier still learns a usable dense-core-versus-periphery boundary from
     it.
  3. Fit ``TabPFNClassifier`` on the reference set with those pseudo-labels.
  4. Score each test sample by its predicted probability of the pseudo-anomaly
     class.

No nearest neighbours and no embedding extraction are involved anywhere: this is
TabPFN's classification head read directly.
"""

import numpy as np
from pyod.models.pca import PCA
from tabpfn import TabPFNClassifier

PSEUDO_ANOMALY_FRACTION = 0.10


def run_tabpfn_pseudolabel(X_train, X_test, seed):
    """Fit on X_train (PCA pseudo-labels -> TabPFNClassifier), return anomaly scores for
    X_test (higher = more anomalous)."""
    pca = PCA(n_components=0.95, random_state=seed)
    pca.fit(X_train)
    pca_scores = pca.decision_scores_

    n_pseudo_anom = max(1, int(round(PSEUDO_ANOMALY_FRACTION * X_train.shape[0])))
    threshold_idx = np.argsort(pca_scores)[-n_pseudo_anom:]
    y_pseudo = np.zeros(X_train.shape[0], dtype=int)
    y_pseudo[threshold_idx] = 1

    clf = TabPFNClassifier(random_state=seed)
    clf.fit(X_train, y_pseudo)

    proba = clf.predict_proba(X_test)
    anomaly_col = list(clf.classes_).index(1)
    return proba[:, anomaly_col]
