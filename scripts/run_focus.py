"""Run ZEN and FOCUS (and the raw-feature kNN baseline) on one (dataset, seed, regime) cell.

This is the single entry point for the proposed methods.  One invocation
produces one JSON file holding every score vector and every AUROC for that
cell, which is the unit ``scripts/aggregate.py`` averages over.

The defaults reproduce the paper's setting without any choices being made at
the command line: the regime's config file fixes the training constants and
the readout setting, and everything else (the last four blocks, two epochs,
epoch-weight averaging, six members, the fold geometry) is fixed in code.

    python scripts/run_focus.py --dataset 44_Wilt --seed 0 --regime noisy

``--regime noisy`` is the contaminated regime of the paper; ``clean`` is the
complementary one.

What one cell does, in order:

  1. the shared loader produces the split; ZEN and FOCUS read at most 200 columns;
  2. ``setup_ft`` builds the engines at the checkpoint's weights and ``score_ft``
     embeds the reference set leave-one-fold-out under the frozen model;
  3. ZEN: the six augmented-context members are embedded on the frozen weights,
     their 24 leave-one-out isolation estimates of the reference samples are
     pooled into one trust weight per sample, each member is scored with the
     soft-cleaned kNN readout on the last four blocks using that weight, and the
     members are combined;
  4. FOCUS: trust weights and the weighted center are computed from the frozen
     embeddings of step 2, the top ``K`` blocks are fine-tuned for two epochs,
     the two epochs' parameters are averaged, and the same six members are
     re-embedded on the adapted weights and scored exactly as in step 3;
  5. the raw-feature kNN baseline is scored on the uncapped features.

Needs a GPU.  Each member is one set of forward passes over a context up to
twice the reference set's size, so a cell costs twelve such sets plus the
fine-tune; see the README for measured times.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adtabpfn.data.datasets import PAPER_47, SEEDS                      # noqa: E402
from adtabpfn.data.loader import get_split                              # noqa: E402
from adtabpfn.methods import readout                                    # noqa: E402
from adtabpfn.methods.augmented import (                                # noqa: E402
    BAGS, column_subsets, embed_member, member_seed,
)
from adtabpfn.methods.tabpfn_ft import (                                # noqa: E402
    EPOCHS, READOUT_BLOCKS, TRUST_K, average_states, cap_wide_features,
    load_averaged, score_ft, setup_ft, train_focus, trust_weights, weighted_center,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_KNN_K = readout.DEFAULT_K   # 20, the raw-feature kNN baseline's neighbour count
PAPER_READOUT_K = readout.DEFAULT_K   # the single-embedding diagnostic readout


def load_config(regime):
    name = {"clean": "focus_clean.json", "noisy": "focus_contaminated.json"}[regime]
    cfg = json.load(open(ROOT / "configs" / name))
    if cfg.get("readout") is None:
        raise SystemExit(f"configs/{name}: no readout setting is fixed for the "
                         f"{regime} regime yet; refusing to run rather than guess one")
    return cfg


def blocks_of(per_block):
    return {b: per_block[b] for b in READOUT_BLOCKS}


def score_members(X_ctx, X_test, cols_list, seed, shared, ro, device, keep=None,
                  prefix=""):
    """Embed and score the six members on the shared module's current weights.

    Two passes.  Pass 1 embeds every member and collects each (member, block)
    representation's standardized leave-one-out distance of the reference
    samples.  Pass 2 pools those 24 estimates into one trust weight per reference
    sample (``readout.pooled_trust``) and scores every member with it; at
    ``lambda = 0`` every weight is one and the pooling has no effect.

    Returns ``(combined_score, member_scores, m_used, trust)``; ``member_scores``
    holds the six per-member score vectors in member order (five bagged, then
    full) and ``trust`` the pooled weight vector.  When ``keep`` is a dict, each
    member's readout-block embeddings are stored in it in half precision under
    ``{prefix}member{r}_{ctx,test}_block{b}``.
    """
    packs, z_list, m_used = [], [], None
    for r, cols in enumerate(cols_list):
        is_full = cols is None
        Xc = X_ctx if is_full else X_ctx[:, cols]
        Xt = X_test if is_full else X_test[:, cols]
        pack = embed_member(Xc, Xt, member_seed(seed, r, is_full), shared,
                            m_cap=ro["m_cap"], blocks=READOUT_BLOCKS, device=device)
        m_used = pack["m"]
        packs.append(pack)
        z_list += [readout.loo_z(pack["ctx_by_block"][b], k=ro["k"]) for b in READOUT_BLOCKS]
        if keep is not None:
            for b in READOUT_BLOCKS:
                keep[f"{prefix}member{r}_ctx_block{b}"] = pack["ctx_by_block"][b].astype(np.float16)
                keep[f"{prefix}member{r}_test_block{b}"] = pack["test_by_block"][b].astype(np.float16)
    trust = readout.pooled_trust(z_list, ro["lambda"])
    member_scores = [readout.multi_block_score(p["ctx_by_block"], p["test_by_block"],
                                               k=ro["k"], lam=ro["lambda"], weights=trust)
                     for p in packs]
    combined = readout.combine_members(member_scores[:BAGS], member_scores[BAGS],
                                       alpha=ro["alpha"])
    return combined, member_scores, m_used, trust


def keep_blocks(keep, prefix, pack):
    """Store a ``score_ft`` pack's readout-block embeddings under ``prefix``."""
    for b in READOUT_BLOCKS:
        keep[f"{prefix}_ctx_block{b}"] = np.asarray(pack["ctx_by_block"][b]).astype(np.float16)
        keep[f"{prefix}_test_block{b}"] = np.asarray(pack["test_by_block"][b]).astype(np.float16)


def run_cell(dataset, seed, regime, data_dir, out_dir, device="cuda", weights_dir=None,
             embeddings_dir=None):
    cfg = load_config(regime)
    ro = cfg["readout"]
    if ro["bags"] != BAGS:
        raise ValueError(f"config asks for {ro['bags']} bagged members; the code fixes {BAGS}")
    t0 = time.time()
    timing = {}
    emb = {} if embeddings_dir is not None else None
    split = get_split(dataset, seed=seed, regime=regime, data_dir=data_dir)
    y = split["y_test"]
    if len(set(y)) < 2:
        raise ValueError(f"{dataset} seed {seed} {regime}: test set has one class only")

    # ZEN and FOCUS read at most 200 columns; every other method reads them all.
    X_ctx, X_test, capped = cap_wide_features(split["X_train"], split["X_test"])
    n, d = X_ctx.shape
    cols_list = column_subsets(d, seed)

    # The frozen model: engines, and the reference set embedded leave-one-fold-out.
    state = setup_ft(X_ctx, seed=seed, K=cfg["trainable_blocks"], device=device)
    shared = state["shared"]
    frozen = score_ft(state, X_test, ks=(PAPER_READOUT_K,), per_block=True)
    last_block = max(frozen["ctx_by_block"])
    E0 = np.asarray(frozen["ctx_by_block"][last_block], dtype=np.float32)
    timing["setup_and_frozen_embedding_s"] = round(time.time() - t0, 1)
    if emb is not None:
        keep_blocks(emb, "frozen", frozen)
        emb["frozen_ctx_lastblock"] = E0.astype(np.float16)

    # ZEN: six members on the frozen weights.
    t1 = time.time()
    s_zen, zen_members, m_used, zen_trust = score_members(
        X_ctx, X_test, cols_list, seed, shared, ro, device, keep=emb, prefix="zen_")
    timing["zen_members_s"] = round(time.time() - t1, 1)

    # FOCUS: trust-weighted compactness fine-tune, then the same six members.
    for p in state["trainable"]:
        p.requires_grad_(True)
    t1 = time.time()
    w, z_trust = trust_weights(E0, cfg["trust_lambda"], k=TRUST_K)
    center = weighted_center(E0, w, next(shared.parameters()).device)
    train_out = train_focus(state, optimizer=cfg["optimizer"], lr=cfg["lr"],
                            batch_size=cfg["batch_size"], epochs=EPOCHS,
                            weight_decay=cfg["weight_decay"], grad_clip=cfg["grad_clip"],
                            weights=w, center=center)
    averaged = average_states(train_out["epoch_states"])
    load_averaged(state, averaged)
    timing["fine_tune_s"] = round(time.time() - t1, 1)
    t1 = time.time()
    s_focus, focus_members, _, focus_trust = score_members(
        X_ctx, X_test, cols_list, seed, shared, ro, device, keep=emb, prefix="focus_")
    timing["focus_members_s"] = round(time.time() - t1, 1)

    # Diagnostics: the paper's single-embedding readout (k = 20, no soft cleaning)
    # on the frozen and on the adapted model.  Not a reported method; they anchor
    # a cell to the frozen-embedding extraction and to the fine-tune.
    adapted = score_ft(state, X_test, ks=(PAPER_READOUT_K,), per_block=True)
    if emb is not None:
        keep_blocks(emb, "adapted", adapted)
    diag_frozen = readout.multi_block_score(blocks_of(frozen["ctx_by_block"]),
                                            blocks_of(frozen["test_by_block"]),
                                            k=PAPER_READOUT_K)
    diag_adapted = readout.multi_block_score(blocks_of(adapted["ctx_by_block"]),
                                             blocks_of(adapted["test_by_block"]),
                                             k=PAPER_READOUT_K)

    # The raw-feature kNN baseline, on the uncapped features every baseline sees.
    s_raw = readout.z_from_ctx_test(split["X_train"], split["X_test"], k=RAW_KNN_K)

    scores = {"ZEN": s_zen, "FOCUS": s_focus, "raw_knn": s_raw}
    auroc = {m: float(roc_auc_score(y, v)) for m, v in scores.items()}
    auprc = {m: float(average_precision_score(y, v)) for m, v in scores.items()}
    gpu = None
    if device.startswith("cuda"):
        import torch
        gpu = torch.cuda.get_device_name(0)
    record = {
        "dataset": dataset, "seed": seed, "regime": regime,
        "config": cfg, "readout_blocks": list(READOUT_BLOCKS), "epochs": EPOCHS,
        "trust_k": TRUST_K, "raw_knn_k": RAW_KNN_K,
        "wide_col_cap_applied": bool(capped), "n_cols_used": int(d),
        "n_reference": int(n), "n_test": int(len(y)),
        "k_effective": int(readout.k_effective(ro["k"], n)),
        "m_synthetic_rows": int(m_used),
        "member_columns": [None if c is None else [int(j) for j in c] for c in cols_list],
        "member_seeds": [member_seed(seed, r, c is None) for r, c in enumerate(cols_list)],
        "train_loss_curve": train_out["loss_curve"],
        "trust_weight_percentiles": {str(p): float(np.percentile(w, p))
                                     for p in (1, 5, 50, 95, 99)},
        "elapsed_s": round(time.time() - t0, 1),
        "timing_s": timing,
        "host": platform.node(), "gpu": gpu,
        "auroc": auroc,
        "auprc": auprc,
        "diagnostics": {
            "paper_readout_frozen_k20": float(roc_auc_score(y, diag_frozen)),
            "paper_readout_adapted_k20": float(roc_auc_score(y, diag_adapted)),
            "ZEN_members": [float(roc_auc_score(y, v)) for v in zen_members],
            "FOCUS_members": [float(roc_auc_score(y, v)) for v in focus_members],
        },
        "trust_weights": np.asarray(w, dtype=float).round(6).tolist(),
        "trust_z": np.asarray(z_trust, dtype=float).round(6).tolist(),
        "readout_trust_pooled": {
            "ZEN": np.asarray(zen_trust, dtype=float).round(6).tolist(),
            "FOCUS": np.asarray(focus_trust, dtype=float).round(6).tolist(),
        },
        "scores": {m: np.asarray(v, dtype=float).round(6).tolist()
                   for m, v in scores.items()},
        "diagnostic_scores": {
            "paper_readout_frozen_k20": np.asarray(diag_frozen, dtype=float).round(6).tolist(),
            "paper_readout_adapted_k20": np.asarray(diag_adapted, dtype=float).round(6).tolist(),
        },
        "member_scores": {
            "ZEN": [np.asarray(v, dtype=float).round(6).tolist() for v in zen_members],
            "FOCUS": [np.asarray(v, dtype=float).round(6).tolist() for v in focus_members],
        },
        "y_test": np.asarray(y, dtype=int).tolist(),
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{dataset}__{regime}__seed{seed}"
    if weights_dir is not None:
        import torch
        wdir = Path(weights_dir)
        wdir.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.half().cpu() for k, v in averaged.items()}, wdir / f"{stem}.pt")
    if emb is not None:
        edir = Path(embeddings_dir)
        edir.mkdir(parents=True, exist_ok=True)
        etmp = edir / f"{stem}.npz.tmp"
        with open(etmp, "wb") as f:
            np.savez_compressed(f, y_test=np.asarray(y, dtype=np.int8), **emb)
        etmp.replace(edir / f"{stem}.npz")
    path = out_dir / f"{stem}.json"
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(record, f)
    tmp.replace(path)
    print(f"{dataset} seed{seed} {regime}: "
          + "  ".join(f"{m}={a * 100:.2f}" for m, a in auroc.items())
          + f"  ({record['elapsed_s']}s)", flush=True)
    return record


def main():
    ap = argparse.ArgumentParser(
        description="Run ZEN, FOCUS and raw-feature kNN on one or more cells.")
    ap.add_argument("--dataset", default=None,
                    help="dataset stem, e.g. 44_Wilt; default: all 47")
    ap.add_argument("--seed", type=int, default=None, help="default: seeds 0-4")
    ap.add_argument("--regime", choices=("clean", "noisy"), required=True)
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "Classical"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "cells"))
    ap.add_argument("--weights-dir", default=None,
                    help="also save FOCUS's averaged trainable parameters here")
    ap.add_argument("--embeddings-dir", default=None,
                    help="also save every member's readout-block embeddings (fp16) here")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--array-index", type=int, default=None,
                    help="dataset_index * 5 + seed, for job arrays (0-234)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip cells whose result file already exists")
    args = ap.parse_args()
    if args.array_index is not None:
        cells = [(PAPER_47[args.array_index // 5], args.array_index % 5)]
    else:
        datasets = [args.dataset] if args.dataset else PAPER_47
        seeds = [args.seed] if args.seed is not None else SEEDS
        cells = [(d, s) for d in datasets for s in seeds]
    for dataset, seed in cells:
        if args.skip_existing and (Path(args.out_dir)
                                   / f"{dataset}__{args.regime}__seed{seed}.json").exists():
            print(f"{dataset} seed{seed} {args.regime}: exists, skipped", flush=True)
            continue
        run_cell(dataset, seed, args.regime, args.data_dir, args.out_dir, args.device,
                 weights_dir=args.weights_dir, embeddings_dir=args.embeddings_dir)


if __name__ == "__main__":
    main()
