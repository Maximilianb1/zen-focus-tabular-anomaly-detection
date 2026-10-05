"""Checks on the twelve PyOD baseline detectors."""

from pathlib import Path

import numpy as np
import pytest

from conftest import require

from adtabpfn.data.loader import get_split
from adtabpfn.methods.pyod_baselines import REGISTRY, run_baseline, _SEEDED

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "Classical"
METHODS = sorted(REGISTRY)


def _synthetic(seed=0, n_normal=200, n_outlier=20):
    rng = np.random.default_rng(seed)
    normal = rng.normal(0, 1, size=(n_normal, 5))
    outliers = rng.normal(9, 1, size=(n_outlier, 5))
    X_train = normal
    X_test = np.vstack([rng.normal(0, 1, size=(50, 5)), outliers])
    y_test = np.array([0] * 50 + [1] * n_outlier)
    return X_train, X_test, y_test


@pytest.mark.parametrize("method", METHODS)
def test_runs_without_error_on_real_data(method):
    require("14_glass")
    split = get_split("14_glass", seed=0, regime="clean", data_dir=DATA_DIR)
    scores = run_baseline(method, split["X_train"], split["X_test"], seed=0)
    assert scores.shape[0] == split["X_test"].shape[0]
    assert np.isfinite(scores).all(), f"{method} produced non-finite scores"


@pytest.mark.parametrize("method", METHODS)
def test_determinism(method):
    require("6_cardio")
    split = get_split("6_cardio", seed=0, regime="clean", data_dir=DATA_DIR)
    a = run_baseline(method, split["X_train"], split["X_test"], seed=0)
    b = run_baseline(method, split["X_train"], split["X_test"], seed=0)
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10,
                                err_msg=f"{method} isn't deterministic for a fixed seed")


@pytest.mark.parametrize("method", sorted(_SEEDED))
def test_seeded_methods_accept_and_apply_random_state(method):
    """Each seeded detector must accept a random_state and return usable scores
    for every seed.

    Whether the output actually changes with the seed is reported rather than
    asserted: for some of these detectors an exact solver path makes the
    randomness moot on small data, which is not a bug.
    """
    require("6_cardio")
    split = get_split("6_cardio", seed=0, regime="clean", data_dir=DATA_DIR)
    results = []
    for s in range(5):
        scores = run_baseline(method, split["X_train"], split["X_test"], seed=s)
        assert scores.shape == (split["X_test"].shape[0],)
        assert np.isfinite(scores).all(), f"{method} seed {s} produced non-finite scores"
        results.append(tuple(np.round(scores, 8)))
    print(f"{method}: {len(set(results))}/5 distinct outputs across seeds 0-4")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dataset", ["14_glass", "29_Pima", "4_breastw"])
def test_orientation_on_real_labeled_data(method, dataset):
    """An orientation check on real benchmark data rather than an extreme
    synthetic offset, which triggers the COF numerical edge case described in
    pyod_baselines.py's module docstring.

    The threshold is 0.3, not 0.5. A sign flip on a detector that should score
    around 0.85 shows up as around 0.15, a large and obvious gap below chance,
    while an AUROC in the high 0.4s is a legitimately weak detector on that
    dataset rather than an inversion. This catches the former only."""
    from sklearn.metrics import roc_auc_score
    split = get_split(dataset, seed=0, regime="clean", data_dir=DATA_DIR)
    scores = run_baseline(method, split["X_train"], split["X_test"], seed=0)
    auc = roc_auc_score(split["y_test"], scores)
    assert auc > 0.3, (
        f"{method} on {dataset}: AUROC {auc:.3f} -- large gap below chance, "
        f"looks like a genuine orientation bug, not just a weak detector"
    )


@pytest.mark.parametrize("method", [m for m in METHODS if m != "DeepSVDD"])
def test_contamination_preserves_ranking(method):
    require("14_glass")
    """contamination only sets the binary-decision threshold: the RANKING of
    continuous scores must be unaffected by its value, which is what AUROC/AUPRC actually
    depend on. (Not exact score equality: IForest's contamination shifts decision_function
    by a verified *constant* -- see pyod_baselines.py's docstring -- which preserves rank
    but not raw value, so exact equality is the wrong invariant to check here.)

    DeepSVDD is excluded here, not silently: verified (Spearman rho ~0.76 between
    contamination=0.1 and 0.3 on identical data/seed) that contamination genuinely changes
    its training, not just a post-hoc threshold -- see pyod_baselines.py's docstring. That's
    why keeping contamination fixed at 0.1 everywhere matters even more for this one."""
    split = get_split("14_glass", seed=0, regime="clean", data_dir=DATA_DIR)
    cls = REGISTRY[method]
    kwargs_a = {"contamination": 0.1}
    kwargs_b = {"contamination": 0.3}
    if method in _SEEDED:
        kwargs_a["random_state"] = 0
        kwargs_b["random_state"] = 0
    if method == "DeepSVDD":
        kwargs_a["n_features"] = kwargs_b["n_features"] = split["X_train"].shape[1]
    clf_a, clf_b = cls(**kwargs_a), cls(**kwargs_b)
    clf_a.fit(split["X_train"])
    clf_b.fit(split["X_train"])
    scores_a = clf_a.decision_function(split["X_test"])
    scores_b = clf_b.decision_function(split["X_test"])
    assert np.array_equal(np.argsort(scores_a), np.argsort(scores_b)), (
        f"{method}: contamination changed the score RANKING -- this would change AUROC/AUPRC"
    )


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        run_baseline("NOT_A_METHOD", np.zeros((5, 2)), np.zeros((5, 2)), seed=0)
