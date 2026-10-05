"""The augmented-context members of ZEN and FOCUS.

ZEN and FOCUS do not embed the reference set once.  They embed it through six
*members*, average their scores, and differ from each other only in the weights
the members run on (the frozen checkpoint for ZEN, the trust-weighted fine-tune
for FOCUS).  Each member is one context construction:

*Column bagging.*  Five members each read a random half of the input columns;
the sixth reads all of them.  The column subsets are drawn once per (dataset,
seed) from their own generator and shared by ZEN and FOCUS, so the two methods
see identical members.

*Context augmentation.*  A member's context is the reference set plus ``m``
synthetic rows drawn independently and uniformly on ``[-1, 1]`` per column, the
range the loader scales every feature to.  The synthetic rows carry the same
kind of arbitrary 0/1 labels the reference rows carry.  They are never embedded
as queries and never enter the kNN reference set: they only change what the
model conditions on when it embeds the real rows.  ``m`` is ``min(n, m_cap)``
with ``n`` the reference-set size, so a small reference set is never outnumbered
by its augmentation.

Fold geometry is the paper's: the reference rows are partitioned into ten
folds, each fold is embedded in the query role against the other nine folds
plus every synthetic row, and the test rows are embedded against all reference
rows plus every synthetic row.  The engine plumbing is ``tabpfn_ft``'s, unchanged.

RNG draw order inside one member, fixed: (1) the synthetic rows, (2) the fold
partition, (3) the arbitrary labels for the reference and synthetic rows.  One
``numpy.random.default_rng(member_seed)`` instance, no global state.  Member
seeds and column subsets are pinned by ``member_seed`` and ``column_subsets`` so
that a cell is reproducible from its (dataset, seed) alone.
"""

import numpy as np

from adtabpfn.methods.tabpfn_ft import (
    _build_engine, _forward_with_layer_capture, _inject, make_folds,
)

N_FOLDS = 10
BAGS = 5                       # column-bagged members; the sixth reads every column
COLUMN_FRACTION = 0.5
MIN_COLUMNS = 2
COLUMN_RNG_OFFSET = 20_000     # column subsets come from default_rng(offset + seed)
BAG_SEED_STRIDE = 1_000        # bagged member r runs on seed + r * stride
FULL_MEMBER_SEED_OFFSET = 5_000


def member_seed(seed, r, is_full):
    """Seed of member ``r`` of a cell run at experiment seed ``seed``."""
    return seed + FULL_MEMBER_SEED_OFFSET if is_full else seed + BAG_SEED_STRIDE * r


def column_subsets(d, seed, bags=BAGS, frac=COLUMN_FRACTION, min_cols=MIN_COLUMNS):
    """The six members' column subsets for a dataset with ``d`` columns.

    Returns a list of ``bags + 1`` entries: ``bags`` sorted integer index arrays
    of size ``max(min_cols, round(frac * d))`` drawn without replacement, then
    ``None`` for the member that reads every column.  On the three-column
    datasets each bagged member reads two of the three columns.  Only when the
    bag size would not be smaller than ``d`` (two columns or fewer; no benchmark
    dataset is that narrow) does every member read every column, and then all
    entries are ``None``.
    """
    n_cols = max(min_cols, int(round(frac * d)))
    if n_cols >= d:
        return [None] * (bags + 1)
    rng = np.random.default_rng(COLUMN_RNG_OFFSET + seed)
    return [np.sort(rng.choice(d, size=n_cols, replace=False)) for _ in range(bags)] + [None]


def synthetic_rows(m, d, rng):
    """``m`` rows drawn independently uniform on [-1, 1] per column."""
    return rng.uniform(-1.0, 1.0, size=(m, d))


def embed_member(X_ctx, X_test, seed, shared, m_cap, blocks, device="cuda",
                 n_folds=N_FOLDS):
    """Embed one member: augmented context, query-role rows, the given weights.

    Args:
        X_ctx: ``(n, d)`` reference rows the member reads (already column-subset).
        X_test: ``(n_test, d)`` test rows, same columns.
        seed: the member's seed (``member_seed``); also the TabPFN estimator seed.
        shared: the transformer module every engine is made to use, by object
            identity.  The frozen checkpoint for ZEN, the adapted weights for
            FOCUS.  Its parameters are left frozen on return.
        m_cap: cap on the number of synthetic rows; ``m = min(n, m_cap)``.
        blocks: block indices whose embeddings are returned.
        device: torch device.
        n_folds: fold count for the query-role embedding of the reference rows.

    Returns:
        ``{"ctx_by_block", "test_by_block", "m", "n_folds"}``; the embeddings
        are ``float32`` arrays with one row per reference / test sample.
    """
    rng = np.random.default_rng(seed)
    n, d = X_ctx.shape
    m = int(min(n, m_cap))
    X_syn = synthetic_rows(m, d, rng).astype(X_ctx.dtype)            # draw 1
    folds = make_folds(np.arange(n), rng, n_folds=n_folds)            # draw 2
    y_rand = rng.integers(0, 2, size=n + m)                           # draw 3

    def context(real_idx):
        X = np.concatenate([X_ctx[real_idx], X_syn])
        y = np.concatenate([y_rand[real_idx], y_rand[n:]])
        if len(np.unique(y)) < 2:
            y = y.copy()
            y[0] = 1 - y[0]
        return X, y

    fold_engines = []
    for fold in folds:
        support = np.setdiff1d(np.arange(n), fold)
        fold_engines.append(_build_engine(*context(support), seed, device))
    full_engine = _build_engine(*context(np.arange(n)), seed, device)

    for e in fold_engines + [full_engine]:
        _inject(e, shared)
    for p in shared.parameters():
        p.requires_grad_(False)

    test_capture, _ = _forward_with_layer_capture(full_engine, shared, X_test)
    test_by_block = {b: test_capture[b] for b in blocks}
    dim = test_by_block[blocks[0]].shape[1]
    ctx_by_block = {b: np.empty((n, dim), dtype=np.float32) for b in blocks}
    for eng, fold in zip(fold_engines, folds):
        capture, _ = _forward_with_layer_capture(eng, shared, X_ctx[fold])
        for b in blocks:
            ctx_by_block[b][fold] = capture[b]

    return {"ctx_by_block": ctx_by_block, "test_by_block": test_by_block,
            "m": m, "n_folds": len(folds)}
