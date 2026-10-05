"""Put the package on the import path and handle a partially downloaded dataset dir.

Tests that need a specific benchmark file are skipped, not failed, when that file
is absent, so ``pytest`` is useful immediately after cloning, after a smoke-sized
download, and after the full one.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data" / "Classical"


def require(dataset):
    """Skip the calling test unless ``dataset`` has been downloaded."""
    if not (DATA_DIR / f"{dataset}.npz").exists():
        pytest.skip(f"{dataset} not downloaded; run scripts/download_data.py")
    return dataset


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False,
                     help="also run tests that can take hours on the widest datasets")


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: can take hours; run with --run-slow")


def pytest_collection_modifyitems(config, items):
    """Skip data-dependent tests whose dataset is missing, and slow tests by default."""
    run_slow = config.getoption("--run-slow")
    for item in items:
        params = getattr(getattr(item, "callspec", None), "params", {})
        ds = params.get("dataset")
        if ds and not (DATA_DIR / f"{ds}.npz").exists():
            item.add_marker(pytest.mark.skip(
                reason=f"{ds} not downloaded; run scripts/download_data.py"))
        if "slow" in item.keywords and not run_slow:
            item.add_marker(pytest.mark.skip(reason="slow; pass --run-slow to include"))
