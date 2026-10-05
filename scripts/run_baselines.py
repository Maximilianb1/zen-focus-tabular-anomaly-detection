"""Run the baseline detectors on one dataset, both regimes, all five seeds.

Every baseline reads the training split exactly as the loader produces it.  In
the contaminated regime that split contains anomalies and nothing is filtered
out of it, for any method, which is the protocol stated in Section 3.1 of the
paper.

This script produces sixteen of the paper's seventeen baselines: the twelve
PyOD detectors, TCCM, DTE-Categorical, the official unsupervised TabPFN
extension and the TabPFN pseudo-labelling control.  The seventeenth,
raw-feature kNN, is produced by ``scripts/run_focus.py``, where it runs
through the same standardized kNN code path as the proposed methods' readout.

    python scripts/run_baselines.py --dataset 44_Wilt

Results are written one JSON per (method, dataset, regime, seed).  The script is
resumable: a cell whose file already records a successful run is skipped, so an
interrupted job can simply be restarted.

Runtime is dominated by TCCM and DTE, which train per dataset, and by uTabPFN,
whose cost scales with the feature count.
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adtabpfn.data.datasets import CAPPED, PAPER_47, SEEDS               # noqa: E402
from adtabpfn.data.loader import get_split                               # noqa: E402
from adtabpfn.methods.dte_categorical import run_dte_categorical         # noqa: E402
from adtabpfn.methods.pyod_baselines import REGISTRY, run_baseline       # noqa: E402
from adtabpfn.methods.tccm import run_tccm                               # noqa: E402

# The two TabPFN-based baselines are imported lazily, so that the fifteen
# detectors that need no GPU stack still run on a machine without one.

ROOT = Path(__file__).resolve().parents[1]
REGIMES = ("clean", "noisy")

# uTabPFN needs one conditional TabPFN fit per raw feature per permutation, so
# its cost scales with the feature count and it does not complete on the three
# widest datasets.  It is dropped there rather than run on a truncated input, so
# every reported uTabPFN number reflects the real mechanism; its aggregates
# therefore cover 44 of 47 datasets and say so wherever they appear.
UTABPFN_SKIP = tuple(CAPPED)
_HAVE_TABPFN = None


def default_device():
    """cuda when it is usable, cpu otherwise.

    Only DTE and TCCM read this; both train small MLPs and run acceptably on a
    CPU, so a machine without a GPU still produces those two baselines rather
    than failing.
    """
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def have_tabpfn():
    """Whether the TabPFN stack is installed.

    Two of the sixteen detectors run here need it. The other fourteen do not, so a
    machine without a GPU stack still runs most of the comparison; the two that
    are skipped say so once, rather than failing at import time.
    """
    global _HAVE_TABPFN
    if _HAVE_TABPFN is None:
        try:
            import tabpfn  # noqa: F401
            _HAVE_TABPFN = True
        except ImportError:
            _HAVE_TABPFN = False
            print("note: tabpfn is not installed; skipping the two TabPFN-based "
                  "baselines (TabPFN-PL and uTabPFN)", flush=True)
    return _HAVE_TABPFN


def out_path(out_dir, method, dataset, regime, seed):
    return Path(out_dir) / f"{method}__{dataset}__{regime}__seed{seed}.json"


def run_cell(out_dir, method, fn, dataset, regime, seed, y_test, device):
    path = out_path(out_dir, method, dataset, regime, seed)
    if path.exists():
        try:
            if json.load(open(path)).get("status") == "OK":
                return
        except (json.JSONDecodeError, OSError):
            pass  # unreadable result: rerun rather than trust it

    record = {"method": method, "dataset": dataset, "regime": regime, "seed": seed,
              "device": device}
    t0 = time.time()
    try:
        scores = np.asarray(fn(), dtype=float)
        record.update({
            "status": "OK", "elapsed_s": round(time.time() - t0, 1),
            "auroc": float(roc_auc_score(y_test, scores)),
            "scores": scores.round(6).tolist(),
        })
        print(f"  OK   {method:22s} {dataset} {regime} seed{seed} "
              f"auroc={record['auroc'] * 100:.2f} ({record['elapsed_s']}s)", flush=True)
    except Exception as e:                                            # noqa: BLE001
        record.update({"status": "FAIL", "detail": f"{type(e).__name__}: {e}",
                       "elapsed_s": round(time.time() - t0, 1)})
        print(f"  FAIL {method:22s} {dataset} {regime} seed{seed}: {record['detail']}",
              flush=True)
        traceback.print_exc()

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(record, f)
    tmp.replace(path)


def run_dataset(dataset, data_dir, out_dir, device):
    print(f"===== {dataset} =====", flush=True)
    for regime in REGIMES:
        for seed in SEEDS:
            split = get_split(dataset, seed=seed, regime=regime, data_dir=data_dir)
            X_train, X_test, y_test = split["X_train"], split["X_test"], split["y_test"]
            if len(set(y_test)) < 2:
                print(f"  skip {dataset} {regime} seed{seed}: test set has one class",
                      flush=True)
                continue

            for name in sorted(REGISTRY):
                run_cell(out_dir, f"pyod_{name}",
                         lambda m=name: run_baseline(m, X_train, X_test, seed),
                         dataset, regime, seed, y_test, device)

            run_cell(out_dir, "dte_categorical",
                     lambda: run_dte_categorical(X_train, X_test, seed=seed, device=device),
                     dataset, regime, seed, y_test, device)
            run_cell(out_dir, "tccm",
                     lambda: run_tccm(X_train, X_test, seed=seed, dataset=dataset,
                                      device=device),
                     dataset, regime, seed, y_test, device)
            if not have_tabpfn():
                continue

            from adtabpfn.methods.tabpfn_pseudolabel import run_tabpfn_pseudolabel
            run_cell(out_dir, "tabpfn_pseudolabel",
                     lambda: run_tabpfn_pseudolabel(X_train, X_test, seed=seed),
                     dataset, regime, seed, y_test, device)

            if dataset in UTABPFN_SKIP:
                path = out_path(out_dir, "utabpfn", dataset, regime, seed)
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    json.dump({"method": "utabpfn", "dataset": dataset, "regime": regime,
                               "seed": seed, "status": "SKIPPED",
                               "detail": "feature count too large; see UTABPFN_SKIP"},
                              open(path, "w"))
                print(f"  skip utabpfn on {dataset} (too wide)", flush=True)
            else:
                from adtabpfn.methods.utabpfn import run_utabpfn
                run_cell(out_dir, "utabpfn",
                         lambda: run_utabpfn(X_train, X_test, seed=seed),
                         dataset, regime, seed, y_test, device)


def main():
    ap = argparse.ArgumentParser(description="Run the baseline detectors on one dataset.")
    ap.add_argument("--dataset", default=None, help="default: all 47, in order")
    ap.add_argument("--array-index", type=int, default=None,
                    help="index into the 47 datasets, for job arrays")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "Classical"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "cells"))
    ap.add_argument("--device", default=None,
                    help="cuda or cpu; defaults to cuda when it is available. Only DTE "
                         "and TCCM use it; the PyOD detectors are CPU-only either way")
    args = ap.parse_args()

    if args.array_index is not None:
        datasets = [PAPER_47[args.array_index]]
    elif args.dataset:
        datasets = [args.dataset]
    else:
        datasets = PAPER_47

    device = args.device or default_device()
    print(f"device: {device}", flush=True)
    for dataset in datasets:
        run_dataset(dataset, args.data_dir, args.out_dir, device)


if __name__ == "__main__":
    main()
