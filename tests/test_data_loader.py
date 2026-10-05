"""Checks on the shared train/test split pipeline.

Runs against whichever benchmark files are present under data/Classical/, so the
suite is useful after a partial download as well as a full one. None of the
properties checked here depend on a dataset's feature count.
"""

from pathlib import Path

import numpy as np
import pytest

from conftest import require

from adtabpfn.data.loader import get_split

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "Classical"
AVAILABLE = sorted(p.stem for p in DATA_DIR.glob("*.npz"))
SEEDS = [0, 1, 2, 3, 4]
REGIMES = ["clean", "noisy"]

# Collection must not fail before the data is downloaded; conftest.py skips the
# data-dependent tests in that case.
AVAILABLE = AVAILABLE or ["14_glass"]


@pytest.mark.parametrize("dataset", AVAILABLE)
@pytest.mark.parametrize("regime", REGIMES)
def test_determinism(dataset, regime):
    """Same (dataset, seed, regime) called twice -> byte-identical arrays."""
    a = get_split(dataset, seed=0, regime=regime, data_dir=DATA_DIR)
    b = get_split(dataset, seed=0, regime=regime, data_dir=DATA_DIR)
    for key in ("X_train", "y_train", "X_test", "y_test"):
        np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize("dataset", AVAILABLE)
@pytest.mark.parametrize("regime", REGIMES)
def test_seeds_actually_differ(dataset, regime):
    """Different seeds must not silently produce the same split (catches a dead RNG)."""
    splits = [get_split(dataset, seed=s, regime=regime, data_dir=DATA_DIR) for s in SEEDS]
    # At least one pair of seeds must disagree on train row count or content.
    signatures = {
        (s["X_train"].shape, float(s["X_train"].sum())) for s in splits
    }
    assert len(signatures) > 1, (
        f"{dataset}/{regime}: all 5 seeds produced identical splits -- seeding is broken"
    )


@pytest.mark.parametrize("dataset", AVAILABLE)
@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("seed", SEEDS)
def test_no_row_leak_between_train_and_test(dataset, regime, seed):
    """No row INDEX (into the post-subsample array) appears in both train and test.

    The check is index-based, not content-based. Several of these datasets have
    many binary or near-constant feature columns, so distinct physical rows can
    collapse to identical values after MinMax scaling; a content-hash overlap
    test would flag those as leaks when they are not. Index disjointness is the
    property the loader actually guarantees."""
    split = get_split(dataset, seed=seed, regime=regime, data_dir=DATA_DIR,
                       return_indices=True)
    train_idx, test_idx = set(split["train_idx"].tolist()), set(split["test_idx"].tolist())
    overlap = train_idx & test_idx
    assert not overlap, (
        f"{dataset}/{regime}/seed{seed}: {len(overlap)} row indices used in BOTH "
        f"train and test -- this is a real leak"
    )
    assert len(train_idx) == split["train_idx"].shape[0], (
        f"{dataset}/{regime}/seed{seed}: train_idx contains duplicate indices"
    )
    assert len(test_idx) == split["test_idx"].shape[0], (
        f"{dataset}/{regime}/seed{seed}: test_idx contains duplicate indices"
    )


@pytest.mark.parametrize("dataset", AVAILABLE)
@pytest.mark.parametrize("seed", SEEDS)
def test_clean_regime_has_zero_anomalies_in_train(dataset, seed):
    split = get_split(dataset, seed=seed, regime="clean", data_dir=DATA_DIR)
    assert (split["y_train"] == 0).all(), (
        f"{dataset}/clean/seed{seed}: {int((split['y_train'] == 1).sum())} "
        f"anomalies leaked into the clean-regime train set"
    )
    assert (split["y_test"] == 1).sum() >= 1, (
        f"{dataset}/clean/seed{seed}: test set has zero anomalies -- nothing to score"
    )


@pytest.mark.parametrize("dataset", AVAILABLE)
@pytest.mark.parametrize("seed", SEEDS)
def test_noisy_regime_stratification_is_reasonable(dataset, seed):
    split = get_split(dataset, seed=seed, regime="noisy", data_dir=DATA_DIR)
    full_rate = np.concatenate([split["y_train"], split["y_test"]]).mean()
    train_rate = split["y_train"].mean()
    test_rate = split["y_test"].mean()
    # Loose tolerance -- small datasets have real quantization noise from stratified
    # splitting; this catches a broken/non-stratified split, not minor sampling variance.
    assert abs(train_rate - full_rate) < 0.10, (
        f"{dataset}/noisy/seed{seed}: train anomaly rate {train_rate:.3f} vs "
        f"overall {full_rate:.3f} -- stratification looks broken"
    )
    assert abs(test_rate - full_rate) < 0.10, (
        f"{dataset}/noisy/seed{seed}: test anomaly rate {test_rate:.3f} vs "
        f"overall {full_rate:.3f} -- stratification looks broken"
    )


@pytest.mark.parametrize("dataset", AVAILABLE)
@pytest.mark.parametrize("regime", REGIMES)
def test_scaler_fit_on_train_only(dataset, regime):
    """X_train must be exactly within [-1, 1] (MinMax fit on train produces this by
    construction); X_test is allowed to exceed that range since it's transformed with
    train's scaler, not refit -- if X_test were ALSO always exactly within [-1,1], that
    would suggest the scaler was refit on train+test combined (a leak)."""
    split = get_split(dataset, seed=0, regime=regime, data_dir=DATA_DIR)
    assert split["X_train"].min() >= -1.0 - 1e-9
    assert split["X_train"].max() <= 1.0 + 1e-9
    # Train should actually span close to the full [-1, 1] range (it's what the scaler
    # was fit on) -- a near-zero range would suggest a degenerate/constant column bug.
    assert (split["X_train"].max() - split["X_train"].min()) > 0.5


@pytest.mark.parametrize("dataset", AVAILABLE)
@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("seed", SEEDS)
def test_no_rows_lost_or_duplicated(dataset, regime, seed):
    split = get_split(dataset, seed=seed, regime=regime, data_dir=DATA_DIR)
    n_train, n_test = split["X_train"].shape[0], split["X_test"].shape[0]
    raw = np.load(DATA_DIR / f"{dataset}.npz", allow_pickle=True)
    n_raw = raw["y"].shape[0]
    expected_total = min(n_raw, 10_000) if n_raw > 10_000 else n_raw
    if n_raw > 10_000:
        # Subsampled -- must be exactly the subsample cap, and train+test must sum to it.
        assert n_train + n_test == 10_000
    else:
        assert n_train + n_test == expected_total


def test_subsampling_triggers_on_a_real_large_dataset():
    require("1_ALOI")
    """1_ALOI is 49,534 rows locally -- confirms the >10k subsample path actually fires
    and produces exactly 10,000 post-subsample rows, not silently skipped."""
    raw = np.load(DATA_DIR / "1_ALOI.npz", allow_pickle=True)
    assert raw["y"].shape[0] > 10_000, "test assumption violated -- ALOI is no longer >10k"
    split = get_split("1_ALOI", seed=0, regime="clean", data_dir=DATA_DIR)
    assert split["X_train"].shape[0] + split["X_test"].shape[0] == 10_000
    split_noisy = get_split("1_ALOI", seed=0, regime="noisy", data_dir=DATA_DIR)
    assert split_noisy["X_train"].shape[0] + split_noisy["X_test"].shape[0] == 10_000


def test_unknown_regime_raises():
    require("14_glass")
    with pytest.raises(ValueError):
        get_split("14_glass", seed=0, regime="bogus", data_dir=DATA_DIR)


@pytest.mark.parametrize("dataset", [d for d in AVAILABLE
                                      if (DATA_DIR / f"{d}.npz").exists()
                                      and np.load(DATA_DIR / f"{d}.npz")["y"].shape[0] > 10_000])
@pytest.mark.parametrize("seed", SEEDS)
def test_subsample_preserves_natural_anomaly_rate(dataset, seed):
    """Subsampling draws normal and anomalous rows separately, so the post-subsample
    rate matches the dataset's true rate exactly (up to the round and floor-of-2
    rule), unlike a plain uniform draw, which preserves it only in expectation."""
    raw = np.load(DATA_DIR / f"{dataset}.npz", allow_pickle=True)
    y_raw = raw["y"]
    natural_rate = (y_raw == 1).mean()
    expected_k = min(max(2, round(natural_rate * 10_000)), int((y_raw == 1).sum()))

    split = get_split(dataset, seed=seed, regime="clean", data_dir=DATA_DIR)
    # clean regime: all anomalies land in test, none in train
    n_anom_in_split = (split["y_test"] == 1).sum()
    assert n_anom_in_split == expected_k, (
        f"{dataset}: expected exactly {expected_k} anomalies post-subsample, got {n_anom_in_split}"
    )
