"""The single shared data pipeline every method in this repository consumes.

One call, one seed, one regime, one dataset produces one fully determined split.
Every method reads its training and test arrays from this function and never
re-derives a split itself, so two methods evaluated on "the same cell" are
provably looking at identical rows.

Protocol, matching Section 3.1 and Appendix A of the paper:

  1. Load an ADBench-format ``.npz`` (keys ``X``, ``y``; ``y`` in {0, 1},
     1 = anomaly).
  2. If ``N > 10,000``: seeded stratified subsample to exactly 10,000 rows,
     without replacement, drawing normal and anomalous rows separately.  The
     anomaly count is ``round(natural_rate * 10,000)``, floored at 2 (so that
     AUROC and AUPRC are computable) and capped at the dataset's true anomaly
     count; normal rows fill the remainder.  Drawing the two pools separately
     preserves the natural anomaly rate exactly rather than in expectation, and
     the draw is without replacement, so it can never duplicate a row.
  3. Split:
       - ``clean``: shuffle the normal-class row indices; the training set is
         the first ``floor(train_frac * N)`` of them, where ``N`` is the size
         after subsampling and ``train_frac`` starts at 0.7 and steps down by
         0.1 only if there are not enough normal rows to reach that count.  The
         test set holds every remaining normal row and every anomalous row, so
         no anomaly can enter training by construction.
       - ``noisy`` (the contaminated regime): a stratified train/test split with
         ``test_size=0.3`` that preserves the dataset's natural anomaly rate on
         both sides.  Nothing is filtered; the training set is handed to every
         method exactly as it comes out of this function.
  4. MinMax-scale features to [-1, 1] with the scaler fitted on the training
     split only.  Labels are never touched by scaling.

Every non-deterministic step uses a single ``numpy.random.default_rng(seed)``
instance created fresh inside the call, never the global NumPy state, so the
result depends only on the (dataset, seed, regime) arguments and never on what
ran before it in the same process or on call order.

The benchmark generator's own duplicate-oversampling of datasets below 1,000
rows is not implemented here.  That step draws rows with replacement before the
train/test split, so identical copies of one physical row land on both sides;
Appendix A.2 of the paper measures the resulting overlap.

The regime is named ``noisy`` in the code; the paper calls it *contaminated*.
"""

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

MAX_SAMPLES = 10_000
REGIMES = ("clean", "noisy")


def get_split(dataset: str, seed: int, regime: str, data_dir: str | Path,
              return_indices: bool = False) -> dict:
    """Load, subsample, split, and scale one dataset for one (seed, regime) cell.

    Args:
        dataset: dataset stem, e.g. ``"44_Wilt"`` (the ``.npz`` file name without
            its extension).
        seed: experiment seed; the paper uses 0 through 4.
        regime: ``"clean"`` or ``"noisy"`` (the contaminated regime).
        data_dir: directory holding the ADBench ``.npz`` files.
        return_indices: also return ``train_idx`` / ``test_idx``, the row indices
            into the post-subsample array that became train and test.  Several
            of the benchmark datasets contain exact-duplicate or near-constant
            feature rows, so index disjointness, not content, is the way to
            check that the two splits share nothing.

    Returns:
        dict with ``X_train``, ``y_train``, ``X_test``, ``y_test`` as NumPy
        arrays, plus the two index arrays when ``return_indices`` is set.
    """
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}, got {regime!r}")

    rng = np.random.default_rng(seed)

    npz_path = Path(data_dir) / f"{dataset}.npz"
    data = np.load(npz_path, allow_pickle=True)
    X = np.asarray(data["X"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=int)
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"{dataset}: X has {X.shape[0]} rows but y has {y.shape[0]}")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError(f"{dataset}: y must be binary 0/1, got {np.unique(y)}")

    if X.shape[0] > MAX_SAMPLES:
        idx_abnormal_all = np.where(y == 1)[0]
        idx_normal_all = np.where(y == 0)[0]
        natural_rate = idx_abnormal_all.shape[0] / X.shape[0]
        n_target_anom = min(max(2, round(natural_rate * MAX_SAMPLES)), idx_abnormal_all.shape[0])
        n_target_normal = min(MAX_SAMPLES - n_target_anom, idx_normal_all.shape[0])
        sampled_anom = rng.choice(idx_abnormal_all, size=n_target_anom, replace=False)
        sampled_normal = rng.choice(idx_normal_all, size=n_target_normal, replace=False)
        idx = np.concatenate([sampled_anom, sampled_normal])
        X, y = X[idx], y[idx]

    all_idx = np.arange(X.shape[0])
    if regime == "noisy":
        train_idx, test_idx = train_test_split(
            all_idx, test_size=0.3, shuffle=True, stratify=y,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
    else:
        idx_normal = np.where(y == 0)[0]
        idx_abnormal = np.where(y == 1)[0]
        rng.shuffle(idx_normal)

        train_frac = 0.7
        train_size = int(train_frac * X.shape[0])
        while train_size >= idx_normal.shape[0] and train_frac > 0.1:
            train_frac -= 0.1
            train_size = int(train_frac * X.shape[0])
        if train_size >= idx_normal.shape[0]:
            raise ValueError(
                f"{dataset}: not enough normal rows ({idx_normal.shape[0]}) for any "
                f"train fraction down to 0.1 of N={X.shape[0]}"
            )

        train_idx = idx_normal[:train_size]
        test_idx = np.concatenate([idx_normal[train_size:], idx_abnormal])
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

    scaler = MinMaxScaler(feature_range=(-1, 1)).fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    out = {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
    }
    if return_indices:
        out["train_idx"] = train_idx
        out["test_idx"] = test_idx
    return out
