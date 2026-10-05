"""Fetch the 47 ADBench "Classical" datasets this repository evaluates on.

The datasets are third-party artifacts and are not redistributed here.  This
script downloads them from the ADBench repository into ``data/Classical/``,
which is where every other script looks for them by default.

    python scripts/download_data.py

Each file is verified after download (it must contain ``X`` and ``y`` arrays of
matching length) and written atomically, so an interrupted run leaves no partial
file behind and can simply be rerun.  Files that already exist are skipped.

Total download is roughly 65 MB.
"""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adtabpfn.data.datasets import PAPER_47, SMOKE                      # noqa: E402

BASE_URL = "https://raw.githubusercontent.com/Minqi824/ADBench/main/adbench/datasets/Classical"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "Classical"


def main():
    ap = argparse.ArgumentParser(description="Download the benchmark datasets.")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--smoke", action="store_true",
                    help="fetch only the two small datasets the smoke test uses")
    args = ap.parse_args()

    names = SMOKE if args.smoke else PAPER_47
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    failed = []
    for name in names:
        out = out_dir / f"{name}.npz"
        if out.exists() and out.stat().st_size > 0:
            print(f"skip {name} (exists)")
            continue
        print(f"downloading {name} ...", flush=True)
        resp = requests.get(f"{BASE_URL}/{name}.npz", timeout=120)
        if resp.status_code != 200:
            print(f"  FAILED (HTTP {resp.status_code})")
            failed.append(name)
            continue
        with tempfile.NamedTemporaryFile(dir=out_dir, suffix=".npz.tmp", delete=False) as f:
            tmp = Path(f.name)
            f.write(resp.content)
        try:
            with np.load(tmp, allow_pickle=False) as data:
                if not {"X", "y"}.issubset(data.files):
                    raise ValueError(f"{name}: missing X/y arrays")
                if len(data["X"]) != len(data["y"]):
                    raise ValueError(f"{name}: X/y row count mismatch")
            tmp.replace(out)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    if failed:
        raise SystemExit(f"\nFailed to download: {failed}")
    print(f"\nAll {len(names)} datasets are in {out_dir}")


if __name__ == "__main__":
    main()
