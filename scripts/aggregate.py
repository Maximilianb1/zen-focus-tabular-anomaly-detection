"""Aggregate per-cell result files into per-dataset means and a leaderboard.

Reads every JSON written by ``run_focus.py`` and ``run_baselines.py``, averages
each method's AUROC over the five seeds per dataset, and reports the mean AUROC
and mean per-dataset rank over the datasets present, exactly as Table 1 does.

    python scripts/aggregate.py --regime noisy

By default a method must be present on all 47 datasets to enter the ranks; a
method missing some datasets is reported with its mean over what it has and is
excluded from the ranking, which is how the paper treats uTabPFN.  Pass
``--allow-partial`` to rank over whatever intersection exists, which is useful
when only a few datasets have been run.

Writes ``leaderboard_<regime>.csv`` and ``per_dataset_<regime>.csv`` next to the
cell files unless ``--out-dir`` says otherwise.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adtabpfn.data.datasets import PAPER_47                              # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Display names, so the output reads like the paper's tables.
DISPLAY = {
    "pyod_LOF": "LOF", "pyod_IForest": "IForest",
    "pyod_PCA": "PCA", "pyod_HBOS": "HBOS", "pyod_OCSVM": "OCSVM",
    "pyod_CBLOF": "CBLOF", "pyod_DeepSVDD": "DeepSVDD", "pyod_ECOD": "ECOD",
    "pyod_COPOD": "COPOD", "pyod_LODA": "LODA", "pyod_SOD": "SOD", "pyod_COF": "COF",
    "dte_categorical": "DTE", "tccm": "TCCM", "utabpfn": "uTabPFN",
    "tabpfn_pseudolabel": "TabPFN-PL", "raw_knn": "raw kNN",
}


def collect(cell_dir, regime):
    """method -> dataset -> list of per-seed AUROCs."""
    per = defaultdict(lambda: defaultdict(list))
    for path in sorted(Path(cell_dir).glob("*.json")):
        try:
            rec = json.load(open(path))
        except (json.JSONDecodeError, OSError):
            print(f"warning: unreadable {path.name}, skipped", file=sys.stderr)
            continue
        if rec.get("regime") != regime:
            continue
        ds = rec["dataset"]
        if "auroc" in rec and isinstance(rec["auroc"], dict):        # run_focus.py cell
            if rec.get("status", "OK") != "OK" and "status" in rec:
                continue
            for method, auroc in rec["auroc"].items():
                per[method][ds].append(float(auroc))
        elif rec.get("status") == "OK":                               # run_baselines.py cell
            name = DISPLAY.get(rec["method"], rec["method"])
            per[name][ds].append(float(rec["auroc"]))
    return per


def main():
    ap = argparse.ArgumentParser(description="Aggregate per-cell results.")
    ap.add_argument("--regime", choices=("clean", "noisy"), required=True)
    ap.add_argument("--cell-dir", default=str(ROOT / "results" / "cells"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--control", default="FOCUS",
                    help="method each other method is tested against")
    ap.add_argument("--allow-partial", action="store_true",
                    help="rank over the datasets present instead of requiring all 47")
    args = ap.parse_args()

    per = collect(args.cell_dir, args.regime)
    if not per:
        raise SystemExit(f"no {args.regime} cells found in {args.cell_dir}")

    means = {m: {d: float(np.mean(v)) for d, v in ds.items()} for m, ds in per.items()}
    counts = {m: {d: len(v) for d, v in ds.items()} for m, ds in per.items()}
    incomplete = {m: sorted(d for d, n in c.items() if n < 5) for m, c in counts.items()}

    full = [m for m, d in means.items() if len(d) == 47] if not args.allow_partial else \
        list(means)
    if not full:
        raise SystemExit("no method covers all 47 datasets; rerun with --allow-partial")
    common = sorted(set.intersection(*(set(means[m]) for m in full)))
    print(f"{args.regime}: {len(means)} methods, {len(common)} datasets ranked, "
          f"{len(full)} methods in the ranking")

    A = 100 * np.stack([np.array([means[m][d] for d in common]) for m in full])
    ranks = np.stack([rankdata(-A[:, j]) for j in range(A.shape[1])], axis=1)
    mean_rank = ranks.mean(axis=1)

    rows = []
    ctrl = args.control if args.control in means else None
    ctrl_vec = (np.array([means[ctrl][d] for d in common]) * 100) if ctrl else None
    for i, m in enumerate(full):
        p = delta = None
        if ctrl_vec is not None and m != ctrl:
            v = A[i]
            if not np.allclose(v, ctrl_vec):
                res = wilcoxon(ctrl_vec, v)
                p = float(getattr(res, "pvalue", res[1]))
            else:
                p = 1.0
            delta = float(ctrl_vec.mean() - v.mean())
        rows.append({"method": m, "mean_auroc": round(float(A[i].mean()), 2),
                     "mean_rank": round(float(mean_rank[i]), 2),
                     "n_datasets": len(common),
                     f"{ctrl or 'control'}_minus_this": None if delta is None else round(delta, 2),
                     "wilcoxon_p": None if p is None else round(p, 4),
                     "cells_missing_seeds": ";".join(incomplete.get(m, [])) or ""})
    partial = [m for m in means if m not in full]
    for m in sorted(partial):
        rows.append({"method": m,
                     "mean_auroc": round(100 * float(np.mean(list(means[m].values()))), 2),
                     "mean_rank": None, "n_datasets": len(means[m]),
                     f"{ctrl or 'control'}_minus_this": None, "wilcoxon_p": None,
                     "cells_missing_seeds": ";".join(incomplete.get(m, [])) or ""})
    rows.sort(key=lambda r: -r["mean_auroc"])

    out_dir = Path(args.out_dir or args.cell_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lb = out_dir / f"leaderboard_{args.regime}.csv"
    with open(lb, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    pd_path = out_dir / f"per_dataset_{args.regime}.csv"
    order = [r["method"] for r in rows]
    with open(pd_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset"] + order)
        for d in sorted(set().union(*(set(means[m]) for m in means)),
                        key=lambda x: PAPER_47.index(x) if x in PAPER_47 else 999):
            w.writerow([d] + [("" if d not in means[m] else round(100 * means[m][d], 2))
                              for m in order])

    width = max(len(r["method"]) for r in rows)
    for r in rows:
        rank = "  --" if r["mean_rank"] is None else f"{r['mean_rank']:5.2f}"
        print(f"  {r['method']:<{width}}  {r['mean_auroc']:6.2f}  rank {rank}  "
              f"(n={r['n_datasets']})")
    print(f"\nwritten {lb}\nwritten {pd_path}")


if __name__ == "__main__":
    main()
