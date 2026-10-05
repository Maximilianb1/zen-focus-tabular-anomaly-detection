"""Regenerate every table and every figure statistic in the paper.

Runs on the CPU in seconds and needs no GPU, no model and no dataset: it reads
``results/official/per_dataset_auroc.json``, which holds each method's
per-dataset AUROC averaged over the five seeds, and recomputes everything the
paper reports from it.

    python scripts/build_paper_assets.py

Outputs, written to ``results/paper_assets/``:

  ``table1.tex``               Table 1, the main results table
  ``table_per_dataset_*.tex``  per-dataset AUROC, two tables per regime
  ``table_auprc.tex``          mean AUPRC and mean AUPRC rank
  ``stats.json``               every number the figures display, plus the
                               paired AUPRC comparisons quoted in the appendix

``stats.json`` covers the figures whose content is numeric: the mean ranks and
Holm-corrected cliques of the two per-regime critical-difference diagrams, the
paired margins of ZEN and FOCUS over every baseline with bootstrap intervals,
the full pairwise comparison matrix, and the regret profiles.  The plotting
code itself is not part of this release; the figures in the paper are drawn
from exactly these numbers.

Every headline value in the paper is asserted before anything is written, so a
mismatch fails loudly rather than producing a plausible-looking wrong table.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adtabpfn.data.datasets import PAPER_47                              # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "results" / "official" / "per_dataset_auroc.json"
AUPRC = ROOT / "results" / "official" / "auprc.json"

OURS = ["ZEN", "FOCUS"]

# family markers used in Table 1
FAMILY = {
    "IForest": "classical", "LOF": "classical",
    "CBLOF": "classical", "HBOS": "classical", "PCA": "classical",
    "OCSVM": "classical", "COPOD": "classical", "ECOD": "classical",
    "LODA": "classical", "SOD": "classical", "COF": "classical",
    "raw kNN": "classical",
    "DeepSVDD": "deep", "DTE": "deep", "TCCM": "deep",
    "uTabPFN": "tabpfn", "TabPFN-PL": "tabpfn",
    **{m: "ours" for m in OURS},
}
MARK = {"deep": r"$^{\mathrm{d}}$", "tabpfn": r"$^{\mathrm{t}}$",
        "classical": "", "ours": ""}
TEX = {"raw kNN": r"raw $k$NN"}


# --------------------------------------------------------------------------- io

def load():
    doc = json.load(open(OFFICIAL, encoding="utf-8"))
    payload = doc["results"]
    # The gate: the headline means recorded at installation time must reproduce.
    for regime, expected in doc["headline"].items():
        for method, value in expected.items():
            got = 100 * float(np.mean(list(payload[regime][method].values())))
            assert abs(got - value) < 0.01, (regime, method, got, value)
    return payload, doc["headline"]


def matrix(field, methods, datasets):
    """(len(methods), len(datasets)) AUROC matrix in percent."""
    return 100 * np.stack([np.array([field[m][d] for d in datasets]) for m in methods])


# ------------------------------------------------------------------ statistics

def wilcoxon_p(a, b):
    if np.allclose(a, b):
        return 1.0
    res = wilcoxon(a, b)
    return float(getattr(res, "pvalue", res[1]))


def pair(field, a, b):
    """Paired per-dataset comparison of two methods over the datasets they share."""
    ds = sorted(set(field[a]) & set(field[b]))
    x = 100 * np.array([field[a][d] for d in ds])
    y = 100 * np.array([field[b][d] for d in ds])
    d_ = x - y
    return {"delta": round(float(d_.mean()), 2), "p": round(wilcoxon_p(x, y), 4),
            "wins": int((d_ > 0).sum()), "ties": int((d_ == 0).sum()),
            "losses": int((d_ < 0).sum()), "n": len(ds)}


def holm(pvalues):
    """Holm step-down over a family of p-values; (index, adjusted p, significant)."""
    order = np.argsort(pvalues)
    out, alive = [], True
    n = len(pvalues)
    for rank_i, idx in enumerate(order):
        adj = float(pvalues[idx]) * (n - rank_i)
        sig = alive and adj < 0.05
        if not sig:
            alive = False
        out.append((int(idx), adj, bool(sig)))
    return out


def cd_data(A, methods):
    """Mean ranks and the maximal non-significant cliques of a ranked field."""
    ranks = np.stack([rankdata(-A[:, j]) for j in range(A.shape[1])], axis=1)
    mean_ranks = ranks.mean(axis=1)
    pairs = list(itertools.combinations(range(len(methods)), 2))
    ps = [wilcoxon_p(A[i], A[j]) for i, j in pairs]
    sigmap = {}
    for idx, _adj, sig in holm(ps):
        sigmap[pairs[idx]] = sig
    srt = np.argsort(mean_ranks)
    cliques = []
    for i in range(len(methods)):
        for j in range(len(methods) - 1, i, -1):
            grp = srt[i:j + 1]
            if all(not sigmap.get((min(a, b), max(a, b)), False)
                   for a, b in itertools.combinations(grp, 2)):
                if not any(set(grp) <= set(c) for c in cliques):
                    cliques.append([int(g) for g in grp])
                break
    return mean_ranks, cliques, len(pairs)


# ----------------------------------------------------------------------- tables

def tex_name(m, bold_ours=False):
    lab = TEX.get(m, m) + MARK[FAMILY[m]]
    if m == "uTabPFN":
        lab += r"$^{\dagger}$"
    if m in OURS:
        lab += " (ours)"
    return r"\textbf{%s}" % lab if (bold_ours and m in OURS) else lab


def build_table1(rows, out_dir):
    """Table 1: two side-by-side blocks, methods ordered by contaminated AUROC."""
    order = sorted(rows, key=lambda m: -rows[m]["noisy"][0])
    half = (len(order) + 1) // 2
    blocks = [order[:half], order[half:]]
    # Per column: the best value in bold, the second best underlined (AUROC:
    # highest; rank: lowest).  Ours carry "(ours)" in the name and are not bold.
    top2 = {}
    for regime in ("noisy", "clean"):
        aurocs = sorted(((v[regime][0], m) for m, v in rows.items() if regime in v),
                        reverse=True)
        ranks = sorted(((v[regime][1], m) for m, v in rows.items()
                        if regime in v and v[regime][1] is not None))
        top2[(regime, "auroc")] = [m for _, m in aurocs[:2]]
        top2[(regime, "rank")] = [m for _, m in ranks[:2]]

    def cell(m, regime, what):
        if regime not in rows[m]:
            return "--"
        mean, rank = rows[m][regime]
        if what == "auroc":
            v = f"{mean:.1f}"
        else:
            if rank is None:
                return "--"
            v = f"{rank:.1f}"
        order = top2[(regime, what)]
        if m == order[0]:
            return r"\textbf{%s}" % v
        if m == order[1]:
            return r"\underline{%s}" % v
        return v

    hdr = r"Method & \multicolumn{2}{c}{Contam.} & \multicolumn{2}{c}{Clean}"
    sub = r" & AUROC & rank & AUROC & rank"
    body = []
    for i in range(half):
        cells = []
        for b in blocks:
            if i < len(b):
                m = b[i]
                cells.append(" & ".join([tex_name(m), cell(m, "noisy", "auroc"),
                                         cell(m, "noisy", "rank"),
                                         cell(m, "clean", "auroc"),
                                         cell(m, "clean", "rank")]))
            else:
                cells.append(" & & & & ")
        body.append(cells[0] + " & " + cells[1] + r"\\")
    tab = "\n".join([r"\begin{tabular}{lrrrr@{\hspace{14pt}}lrrrr}", r"\toprule",
                     hdr + " & " + hdr + r"\\",
                     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}"
                     r"\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
                     sub + " &" + sub + r"\\", r"\midrule"] + body
                    + [r"\bottomrule", r"\end{tabular}"])
    (out_dir / "table1.tex").write_text(tab + "\n", encoding="utf-8")
    return order


def build_per_dataset_tables(field, regime, out_dir, datasets):
    """Per-dataset AUROC of every method, split over two tables."""
    methods = sorted(field, key=lambda m: -np.mean(list(field[m].values())))
    half = (len(methods) + 1) // 2
    for part, group in enumerate((methods[:half], methods[half:]), start=1):
        lines = [r"\begin{tabular}{l" + "r" * len(group) + "}", r"\toprule",
                 "Dataset & " + " & ".join(tex_name(m) for m in group) + r"\\",
                 r"\midrule"]
        for d in datasets:
            vals = []
            for m in group:
                vals.append("--" if d not in field[m] else f"{100 * field[m][d]:.1f}")
            lines.append(d.split("_", 1)[1].replace("_", r"\_") + " & "
                         + " & ".join(vals) + r"\\")
        means = [f"{100 * np.mean(list(field[m].values())):.1f}" for m in group]
        lines += [r"\midrule", r"\textit{Mean} & " + " & ".join(means) + r"\\",
                  r"\bottomrule", r"\end{tabular}"]
        (out_dir / f"table_per_dataset_{regime}_{part}.tex").write_text(
            "\n".join(lines) + "\n", encoding="utf-8")


def build_auprc_table(out_dir, coverage):
    """Mean AUPRC and mean per-dataset AUPRC rank, both regimes.

    Two rules, the same ones the paper states for this table: a method's AUPRC is
    reported only where its stored score vectors reproduce its official AUROC
    (``gate`` PASS in ``results/official/auprc.json``; a failing method is withheld
    and printed as "--"), and every method is averaged over the datasets of its
    official AUROC coverage (``coverage``; uTabPFN covers 44 of 47 and is unranked).
    Returns the per-method summary and the paired comparisons quoted in the prose.
    """
    raw = json.load(open(AUPRC, encoding="utf-8"))
    per, withheld = {}, {}
    for regime in ("noisy", "clean"):
        per[regime], withheld[regime] = {}, []
        for m, v in raw[regime]["methods"].items():
            if m not in FAMILY or not isinstance(v, dict) or "auprc_dataset_mean" not in v:
                continue
            if v.get("gate") not in ("PASS", "PASS-REEXTRACT"):
                withheld[regime].append(m)
                continue
            cover = set(coverage[regime][m])
            per[regime][m] = {d: x for d, x in v["auprc_dataset_mean"].items() if d in cover}
            assert len(per[regime][m]) == len(cover), (regime, m)
    names = sorted(set(per["noisy"]) | set(per["clean"]) | set(withheld["noisy"]) | set(withheld["clean"]))
    summary, pairs = {}, {}
    for regime in ("noisy", "clean"):
        present = [m for m in names if m in per[regime]]
        full = [m for m in present if len(per[regime][m]) == 47]
        common = sorted(set.intersection(*(set(per[regime][m]) for m in full)))
        assert len(common) == 47
        A = np.stack([np.array([per[regime][m][d] for d in common]) for m in full])
        mr = np.stack([rankdata(-A[:, j]) for j in range(A.shape[1])], axis=1).mean(axis=1)
        for m in present:
            summary.setdefault(m, {})[regime] = (
                float(np.mean(list(per[regime][m].values()))),
                float(mr[full.index(m)]) if m in full else None)
        means = {m: float(A[i].mean()) for i, m in enumerate(full)}
        ranks = {m: float(mr[i]) for i, m in enumerate(full)}
        pairs[regime] = {
            "withheld": withheld[regime],
            "best_mean": max(means, key=means.get), "best_rank": min(ranks, key=ranks.get),
            "pairs": {}}
        for a, b in [("FOCUS", "ZEN"), ("FOCUS", "IForest"), ("ZEN", "IForest"),
                     ("FOCUS", "raw kNN"), ("ZEN", "raw kNN"), ("FOCUS", "TCCM"),
                     ("FOCUS", "DTE"), ("FOCUS", "TabPFN-PL"), ("FOCUS", "DeepSVDD")]:
            if a in full and b in full:
                x, y = A[full.index(a)], A[full.index(b)]
                pairs[regime]["pairs"][f"{a} vs {b}"] = {
                    "delta": round(float((x - y).mean()), 2), "p": round(wilcoxon_p(x, y), 4),
                    "wins": int((x > y).sum()), "ties": int((x == y).sum()),
                    "losses": int((x < y).sum()), "n": len(common)}
    order = sorted(summary, key=lambda m: -(summary[m].get("noisy", (-1,))[0]))
    marks = {m: r"$^{\mathrm{a}}$" for m in withheld["noisy"] + withheld["clean"]}

    top2 = {}
    for regime in ("noisy", "clean"):
        by_mean = sorted(((v[regime][0], m) for m, v in summary.items() if regime in v),
                         reverse=True)
        by_rank = sorted(((v[regime][1], m) for m, v in summary.items()
                          if regime in v and v[regime][1] is not None))
        top2[(regime, "auprc")] = [m for _, m in by_mean[:2]]
        top2[(regime, "rank")] = [m for _, m in by_rank[:2]]

    def cell(m, regime, what):
        if regime not in summary[m]:
            return "--"
        mean, rank = summary[m][regime]
        if what == "auprc":
            v = f"{mean:.1f}"
        else:
            if rank is None:
                return "--"
            v = f"{rank:.1f}"
        order = top2[(regime, what)]
        if m == order[0]:
            return r"\textbf{%s}" % v
        if m == order[1]:
            return r"\underline{%s}" % v
        return v

    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Method & \multicolumn{2}{c}{Contam.} & \multicolumn{2}{c}{Clean}\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r" & AUPRC & rank & AUPRC & rank\\", r"\midrule"]
    for m in order:
        lines.append(" & ".join([tex_name(m) + marks.get(m, ""), cell(m, "noisy", "auprc"),
                                 cell(m, "noisy", "rank"), cell(m, "clean", "auprc"),
                                 cell(m, "clean", "rank")]) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "table_auprc.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary, pairs


# ------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Rebuild the paper's tables and statistics.")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "paper_assets"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data, headline = load()
    print("official values verified against the recorded headline means")

    fields = {}
    for regime in ("noisy", "clean"):
        fields[regime] = dict(data[regime])
    datasets = sorted(set(fields["noisy"]["FOCUS"]), key=PAPER_47.index)
    assert len(datasets) == 47

    stats = {}
    rows = {}
    for regime in ("noisy", "clean"):
        M = fields[regime]
        ranked = [m for m in M if m != "uTabPFN"]
        A = matrix(M, ranked, datasets)
        mr, cliques, n_pairs = cd_data(A, ranked)
        for i, m in enumerate(ranked):
            rows.setdefault(m, {})[regime] = (float(A[i].mean()), float(mr[i]))
        rows.setdefault("uTabPFN", {})[regime] = (
            100 * float(np.mean(list(M["uTabPFN"].values()))), None)
        means = {m: float(A[i].mean()) for i, m in enumerate(ranked)}
        assert max(means, key=means.get) == "FOCUS", f"FOCUS is not the best mean AUROC ({regime})"
        stats[regime] = {
            "n_methods_ranked": len(ranked), "n_pairs": n_pairs,
            "mean_auroc": {m: round(v, 2) for m, v in means.items()},
            # four decimals: a figure that prints one decimal must round the exact
            # rank, not a two-decimal one (4.947 -> 4.9, but 4.95 -> 5.0).
            "mean_rank": {m: round(float(mr[i]), 4) for i, m in enumerate(ranked)},
            "cliques": [[ranked[g] for g in c] for c in cliques if len(c) > 1],
        }

    order = build_table1(rows, out_dir)
    print(f"table1.tex: {len(order)} methods")

    for regime in ("noisy", "clean"):
        build_per_dataset_tables(fields[regime], regime, out_dir, datasets)
    print("per-dataset tables written for both regimes")

    auprc, auprc_pairs = build_auprc_table(out_dir, data)
    stats["auprc"] = auprc_pairs
    print(f"table_auprc.tex: {len(auprc)} methods; withheld: "
          f"{auprc_pairs['noisy']['withheld']} / {auprc_pairs['clean']['withheld']}")

    # --- named pairwise comparisons quoted in the prose -----------------------
    baselines = [m for m in fields["noisy"] if m not in OURS]
    for regime in ("noisy", "clean"):
        stats[regime]["pairs"] = {f"{a} vs {b}": pair(fields[regime], a, b)
                                  for a in OURS for b in baselines + ["ZEN"] if a != b}

    # --- paired margins with bootstrap intervals, both methods, both regimes --
    rng = np.random.default_rng(0)
    for regime in ("noisy", "clean"):
        for ours in OURS:
            margins = {}
            for b in baselines:
                ds = sorted(set(fields[regime][b]) & set(fields[regime][ours]))
                delta = 100 * (np.array([fields[regime][ours][d] for d in ds])
                               - np.array([fields[regime][b][d] for d in ds]))
                boot = delta[rng.integers(0, len(delta), (10000, len(delta)))].mean(axis=1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                st = pair(fields[regime], ours, b)
                margins[b] = {"mean": st["delta"], "ci95": [round(float(lo), 2), round(float(hi), 2)],
                              "p": st["p"], "wins": st["wins"], "n": st["n"]}
            stats[regime][f"margins_{ours}"] = {
                "n_baselines": len(margins),
                "n_significant": sum(1 for v in margins.values() if v["p"] < 0.05),
                "n_positive": sum(1 for v in margins.values() if v["mean"] > 0),
                "per_baseline": margins}

    # --- pairwise comparison matrix, contaminated ------------------------------
    stats["comparison_matrix_contaminated"] = {
        "note": "row minus column; p-values as computed, before any correction",
        "cells": {r: {c: pair(fields["noisy"], r, c) for c in baselines} for r in OURS},
    }

    # --- regret profiles -------------------------------------------------------
    regret = {}
    for regime in ("noisy", "clean"):
        M = fields[regime]
        methods = [m for m in M if m != "uTabPFN"]
        A = matrix(M, methods, datasets)
        gaps = A.max(axis=0)[None, :] - A
        taus = [round(t, 2) for t in np.arange(0, 10.01, 0.25)]
        regret[regime] = {
            "mean_regret": {m: round(float(gaps[i].mean()), 2) for i, m in enumerate(methods)},
            "tau_grid": taus,
            "fraction_within_tau": {m: [round(float((gaps[i] <= t).mean()), 4) for t in taus]
                                    for i, m in enumerate(methods)},
        }
    stats["regret_profiles"] = regret
    stats["headline"] = headline

    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    for regime in ("noisy", "clean"):
        label = "contaminated" if regime == "noisy" else "clean"
        for ours in OURS:
            mg = stats[regime][f"margins_{ours}"]
            print(f"{label} {ours}: mean AUROC {stats[regime]['mean_auroc'][ours]:.2f}, "
                  f"mean rank {stats[regime]['mean_rank'][ours]:.2f} of {stats[regime]['n_methods_ranked']}; "
                  f"margins positive over {mg['n_positive']}/{mg['n_baselines']} baselines, "
                  f"{mg['n_significant']} significant")
    print("written to", out_dir.relative_to(ROOT).as_posix() if out_dir.is_relative_to(ROOT) else str(out_dir).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
