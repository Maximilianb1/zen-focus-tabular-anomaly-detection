"""The TabPFN backbone: engines, embedding extraction, and the FOCUS fine-tune.

This module holds everything that touches the backbone.

``setup_ft`` builds the engines at the checkpoint's weights, with one shared
trainable module, and embeds the reference set leave-one-fold-out under the
frozen model (``score_ft``).  Those frozen embeddings are where FOCUS's trust
weights and its fixed center come from; the six augmented-context members that
ZEN and FOCUS actually score with live in ``augmented.py`` and run on the
shared module this file manages.

*FOCUS* fine-tunes the top ``K`` blocks under a trust-weighted fixed-center
compactness loss, for exactly two epochs, and averages the parameters saved
after epoch 1 and epoch 2 into a single adapted model.  Every reference row
gets a trust weight ``w_i = clip(exp(-lam * z_i), 1e-3, 1e3)`` from its own
leave-one-out kNN distance among the other reference rows, in the frozen
final-block embedding (``trust_weights``).  The weights enter in both places:
the center is the weighted mean of the frozen embeddings (``weighted_center``)
and the loss is ``sum_i w_i ||psi(x_i) - c||^2 / sum_i w_i`` over each batch.
Under contamination the center is therefore pulled toward the well-supported
part of the reference set rather than toward a mean the anomalies helped
define, and the loss spends less gradient contracting isolated rows.  At
``lam = 0`` every weight is one and the loop is the plain fixed-center
compactness fine-tune.  The weights are computed once, at the frozen model, and
never updated: recomputing them as the model adapts would let the model
down-weight whatever it finds inconvenient.  ``train_focus`` runs the loop and
returns the two parameter snapshots; ``average_states`` combines them;
``load_averaged`` installs the result in the shared module.

Mechanics that are not obvious from the TabPFN API:

  - ``TabPFNClassifier.fit()`` reloads checkpoint weights from disk on every
    call, so a fitted classifier cannot simply be re-fit mid-training without
    wiping progress.  Instead every engine is fitted once at initialization
    (``fit`` caches *data* preprocessing, which does not depend on model
    weights) and the freshly loaded module inside each engine is then replaced,
    by object identity, with one shared trainable module (``_inject``).  All
    later forwards through any engine automatically use the current weights.
  - The injection point is ``clf.executor_.model_caches[0]._models``.  With a
    single device the cache holds ``clf.models_[0]`` by identity, so replacing
    that one entry (plus ``clf.models_[0]`` itself, which frees the orphaned
    copy) is complete.  ``_inject`` asserts the single-device assumption.
  - Gradients flow once ``executor_.inference_mode`` is set to False:
    ``_call_model`` wraps its forward in ``torch.inference_mode(...)``.
  - ``iter_outputs(..., only_return_standard_out=False)`` yields a dict whose
    ``test_embeddings`` entry is the post-``output_norm`` embedding of the query
    rows at the last block.  Earlier blocks are captured with forward hooks and
    pushed through the same ``output_norm`` so that all 24 reads are comparable;
    ``_forward_with_layer_capture`` asserts numerically that its capture of the
    last block equals the standard read from the same forward pass.

Train/test role symmetry.  TabPFN embeds a sample differently depending on
whether the sample sits in the context or arrives as a query.  Reference rows
therefore get *query-role* embeddings through a fixed 10-fold partition: each
fold's engine is conditioned on the other nine folds and that fold's rows are
forwarded as queries.  Training batches are drawn per fold the same way, so the
rows the loss sees occupy the role test rows will occupy at scoring time.  Test
rows are embedded against the full reference set.

Context labels.  TabPFN expects labelled context and anomaly detection provides
none, so each run passes a fixed arbitrary label vector: a random 0/1 draw taken
from the run's seed.  The labels carry no information about which samples are
anomalous and the classifier head is never read.

RNG draw order: (1) the dummy labels for the whole context, (2) the fold
partition, (3) the per-epoch batch shuffles.
One ``numpy.random.default_rng(seed)`` instance, no global state.

Heavy imports (``torch``, ``tabpfn``) are deferred to call time so the pure
helpers stay importable on a machine without a GPU stack.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors

from adtabpfn.methods.raw_knn import run_raw_knn, DEFAULT_KS

# Shared constants.  The values that differ between regimes (learning rate,
# batch size, K, gradient clipping, the readout setting, the trust strength)
# live in configs/ and are passed in explicitly.
N_FOLDS = 10
WIDE_COL_CAP = 200
WIDE_COL_CAP_SEED = 54321
READOUT_BLOCKS = (20, 21, 22, 23)   # the last four of TabPFN's 24
EPOCHS = 2
TRUST_K = 20                         # neighbours behind the trust weights
TRUST_WEIGHT_CLIP = (1e-3, 1e3)

ADAMW_WEIGHT_DECAY = 0.0


# ---------------------------------------------------------------------------
# Pure helpers (NumPy only, importable without torch/tabpfn)
# ---------------------------------------------------------------------------

def make_folds(indices, rng, n_folds=N_FOLDS):
    """Partition ``indices`` into ``n_folds`` near-equal shuffled folds.

    The fold count reduces automatically for a very small reference set, never
    below two, so the leave-one-fold-out geometry still exists there.
    """
    indices = np.asarray(indices)
    n_folds_eff = max(2, min(n_folds, len(indices)))
    perm = rng.permutation(indices)
    return [np.sort(f) for f in np.array_split(perm, n_folds_eff)]


def cap_wide_features(X_train, X_test, col_cap=WIDE_COL_CAP, seed=WIDE_COL_CAP_SEED):
    """Deterministic column subsample for datasets wider than ``col_cap``.

    Past 200 input columns the TabPFN library switches to an internal ensemble
    of estimators, which the single shared trainable module of this
    implementation cannot accommodate.  On a wider dataset a seeded random
    subset of at most ``col_cap`` columns is kept, identically for reference and
    test rows.  Three of the 47 datasets are affected (Appendix A.3); every
    other method in the comparison reads every column.

    Columns that are exactly constant in the reference set are excluded before
    the draw.  A constant column provably carries no conditioning information
    for a context-conditioned model, so spending a scarce slot on one is waste.
    It is the only exclusion applied: ranking columns by variance would rank by
    how the *normal* data spreads, which can delete the rare-activation columns
    where anomalies live.

    Returns ``(X_train, X_test, capped)``.  ``col_cap=None`` disables capping.
    """
    d = X_train.shape[1]
    if col_cap is None or d <= col_cap:
        return X_train, X_test, False
    non_constant = np.where(X_train.min(axis=0) != X_train.max(axis=0))[0]
    if len(non_constant) == 0:
        raise ValueError("every column is constant in the reference set -- nothing to model")
    if len(non_constant) <= col_cap:
        cols = non_constant
    else:
        cols = np.sort(np.random.default_rng(seed).choice(non_constant, size=col_cap,
                                                          replace=False))
    return X_train[:, cols], X_test[:, cols], True


def trust_weights(E0, lam, k=TRUST_K):
    """Per-reference-row trust weights from the frozen final-block embeddings.

    ``E0`` is the ``(n, D)`` leave-one-fold-out embedding of the reference set
    under the frozen model.  Each row's leave-one-out mean distance to its ``k``
    nearest other rows is standardized over the reference set, and the weight
    is ``clip(exp(-lam * z), 1e-3, 1e3)``.  Returns ``(w, z)``; ``lam = 0`` gives
    all ones.  Only reference rows are involved.
    """
    E0 = np.asarray(E0, dtype=np.float32)
    n = len(E0)
    if lam == 0.0:
        return np.ones(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    k_eff = min(k, n - 2)
    nn = NearestNeighbors(n_neighbors=k_eff + 1, n_jobs=-1).fit(E0)
    d, _ = nn.kneighbors(E0)
    loo = d[:, 1:k_eff + 1].mean(axis=1)
    z = (loo - loo.mean()) / (loo.std() or 1.0)
    return np.clip(np.exp(-lam * z), *TRUST_WEIGHT_CLIP).astype(np.float64), z


def weighted_center(E0, w, device):
    """The fixed center: the ``w``-weighted mean of the frozen embeddings ``E0``.

    With ``w`` all ones this is the plain mean.  Returned as a detached torch
    tensor on ``device``; it is computed once and never updated.
    """
    import torch
    E = torch.as_tensor(np.asarray(E0, dtype=np.float32), device=device)
    wt = torch.as_tensor(np.asarray(w, dtype=np.float32), device=device)
    return ((E * wt[:, None]).sum(dim=0) / wt.sum()).detach()


# ---------------------------------------------------------------------------
# Engines and gradient-carrying forwards
# ---------------------------------------------------------------------------

class _Engine:
    """A fitted TabPFN classifier whose cached module is the shared trainable one.

    ``n_context`` is the number of context rows the engine was fitted on, needed
    to slice the query rows out of a per-block hook capture.
    """

    def __init__(self, clf, n_context):
        self.clf = clf
        self.n_context = n_context


def _build_engine(X_ctx, y_ctx, seed, device):
    from tabpfn import TabPFNClassifier
    assert len(np.unique(y_ctx)) == 2, (
        "engine context must contain both dummy classes; if this fires the context is "
        "degenerate")
    clf = TabPFNClassifier(n_estimators=1, random_state=seed, device=device)
    clf.fit(X_ctx, y_ctx)
    return _Engine(clf, X_ctx.shape[0])


def _inject(engine, shared):
    """Replace the engine's freshly loaded module with the shared trainable one."""
    cache = engine.clf.executor_.model_caches[0]
    devices = cache.get_devices()
    assert len(devices) == 1, f"expected a single-device cache, got {devices}"
    cache._models = {devices[0]: shared}
    engine.clf.models_[0] = shared


def _prep_X(clf, X):
    """Replicate the library's own input path so direct forwards see identical input."""
    from tabpfn.base import ensure_compatible_predict_input_sklearn, fix_dtypes
    X = ensure_compatible_predict_input_sklearn(X, clf)
    X = fix_dtypes(X, cat_indices=clf.categorical_features_indices)
    return clf.ordinal_encoder_.transform(X)


def _forward_embeddings(engine, X, grad=False):
    """Query-role last-block (post-``output_norm``) embeddings of ``X``.

    Returns a torch tensor of shape ``(n, D)``, carrying gradients only when
    ``grad`` is set.
    """
    import torch
    clf = engine.clf
    Xp = _prep_X(clf, X)
    clf.executor_.inference_mode = not grad

    def _run():
        outs = list(clf.executor_.iter_outputs(
            Xp, autocast=False, task_type="multiclass", only_return_standard_out=False))
        assert len(outs) == 1, (
            f"expected 1 ensemble output (n_estimators=1), got {len(outs)} -- the library "
            "auto-expanded internally, which the column cap exists to prevent")
        output, _cfg = outs[0]
        return output["test_embeddings"].squeeze(1)

    if grad:
        return _run()
    with torch.no_grad():
        return _run()


def _forward_with_layer_capture(engine, shared, X):
    """One no-grad forward capturing every block's query-role output.

    Each capture is pushed through the model's own ``output_norm`` so all blocks
    are read at the same point as the standard last-block read.  Returns
    ``(per_block, standard)``.  The last block's capture is asserted equal to
    the standard read from the very same forward, so a drift between the capture
    machinery and the model's real read path fails loudly.
    """
    import torch
    captures = {}
    hooks = []

    def _mk_hook(idx):
        def hook(_module, _inputs, output):
            captures[idx] = output[0]
        return hook

    for idx, block in enumerate(shared.icl_blocks):
        hooks.append(block.register_forward_hook(_mk_hook(idx)))
    try:
        standard = _forward_embeddings(engine, X, grad=False)
    finally:
        for h in hooks:
            h.remove()

    n_ctx = engine.n_context
    per_block = {}
    with torch.no_grad():
        for idx, x in captures.items():
            assert x.shape[0] == 1, f"expected batch dim 1, got {x.shape}"
            q = shared.output_norm(x)[0, n_ctx:, :]
            per_block[idx] = q.float().cpu().numpy()
    last = max(per_block)
    std_np = standard.float().cpu().numpy()
    assert np.allclose(per_block[last], std_np, atol=1e-4), (
        "layer-capture self-check failed: last block capture != standard read")
    return per_block, std_np


# ---------------------------------------------------------------------------
# Setup, training, scoring
# ---------------------------------------------------------------------------

def setup_ft(X_ctx, seed, K, device="cuda"):
    """Build everything at initial weights: engines, the trainable module, the center.

    ``K`` is the number of trailing transformer blocks left trainable (12 in the
    clean regime, 6 in the contaminated one).  Every other parameter is frozen.

    The loss center ``c`` is the mean of the reference set's leave-one-fold-out
    embeddings under the *frozen* extractor.  It is computed once here and never
    updated, following the fixed-center convention; keeping it fixed also avoids
    the collapse failure mode of a learned center.

    Returns a state dict consumed by ``train_focus`` and ``score_ft``.  The rng
    it carries has already advanced past draws 1 and 2, so training's per-epoch
    shuffles continue the same stream.
    """
    import torch

    rng = np.random.default_rng(seed)
    n = X_ctx.shape[0]
    y_dummy = rng.integers(0, 2, size=n)          # draw 1: fixed arbitrary context labels
    folds = make_folds(np.arange(n), rng)         # draw 2: leave-one-fold-out partition

    fold_engines = []
    for fold in folds:
        support = np.setdiff1d(np.arange(n), fold)
        fold_engines.append(_build_engine(X_ctx[support], y_dummy[support], seed, device))
    full_engine = _build_engine(X_ctx, y_dummy, seed, device)

    # One shared trainable module: the first fold engine's freshly loaded copy
    # becomes canonical and every engine gets it injected (idempotently for that
    # first one).
    shared = fold_engines[0].clf.models_[0]
    for e in fold_engines + [full_engine]:
        _inject(e, shared)

    for p in shared.parameters():
        p.requires_grad_(False)
    trainable = []
    for block in list(shared.icl_blocks)[-K:]:
        for p in block.parameters():
            p.requires_grad_(True)
            trainable.append(p)

    t0_embs = [_forward_embeddings(eng, X_ctx[fold], grad=False)
               for eng, fold in zip(fold_engines, folds)]
    center = torch.cat(t0_embs).mean(dim=0).detach()

    return {"X_ctx": X_ctx, "seed": seed, "K": K, "device": device, "rng": rng,
            "y_dummy": y_dummy, "folds": folds, "fold_engines": fold_engines,
            "full_engine": full_engine, "shared": shared, "trainable": trainable,
            "center": center}


def _compactness_loss(emb, center):
    return ((emb - center) ** 2).sum(dim=1).mean()


def _make_optimizer(name, trainable, lr, weight_decay=None):
    """AdamW with a constant learning rate, the only optimizer the paper uses."""
    import torch
    if name != "adamw":
        raise ValueError(f"unknown optimizer {name!r}; only 'adamw' is supported")
    wd = ADAMW_WEIGHT_DECAY if weight_decay is None else weight_decay
    return torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)


def train_focus(state, optimizer="adamw", lr=1e-4, batch_size=16, epochs=EPOCHS,
                weight_decay=0.0, grad_clip=None, weights=None, center=None,
                progress_fn=None):
    """Fine-tune under the trust-weighted fixed-center loss for exactly ``epochs`` epochs.

    ``weights`` is the per-reference-row trust vector from ``trust_weights`` and
    ``center`` the matching ``weighted_center``; each batch's loss is
    ``sum_i w_i ||psi(x_i) - c||^2 / sum_i w_i``.  Normalizing by the weight sum
    rather than the batch size keeps the loss scale, and with it the effective
    step size, independent of the trust strength.  With ``weights=None`` (all
    ones) and ``center=None`` (the state's unweighted center) this is the plain
    fixed-center compactness fine-tune.

    The learning rate is constant; there is no scheduler, no validation split and
    no early stopping, so epoch *i* of a run does not depend on how many epochs
    follow it.  The whole reference set trains, including, in the contaminated
    regime, the anomalies it contains; nothing is told which samples those are,
    and the trust weights are the only place the reference rows are treated
    unequally.

    Returns ``{"loss_curve": [...], "epoch_states": [state_dict, ...]}`` where
    each entry of ``epoch_states`` is the trainable parameters after that epoch,
    stored as half precision on the CPU.  ``average_states`` reads them back at
    full precision.
    """
    import torch

    X_ctx, rng = state["X_ctx"], state["rng"]
    center = state["center"] if center is None else center
    folds, fold_engines = state["folds"], state["fold_engines"]
    opt = _make_optimizer(optimizer, state["trainable"], lr, weight_decay=weight_decay)
    wt = None if weights is None else torch.as_tensor(
        np.asarray(weights, dtype=np.float32), device=center.device)

    loss_curve, epoch_states = [], []
    for epoch in range(1, epochs + 1):
        batch_losses = []
        for fold_i in rng.permutation(len(folds)):        # draw 3, per epoch
            fold = folds[fold_i]
            order = rng.permutation(len(fold))
            for start in range(0, len(fold), batch_size):
                batch = fold[order[start:start + batch_size]]
                emb = _forward_embeddings(fold_engines[fold_i], X_ctx[batch], grad=True)
                if wt is None:
                    loss = _compactness_loss(emb, center)
                else:
                    bw = wt[torch.as_tensor(batch, device=wt.device, dtype=torch.long)]
                    loss = (bw * ((emb - center) ** 2).sum(dim=1)).sum() / bw.sum()
                opt.zero_grad()
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(state["trainable"], grad_clip)
                opt.step()
                batch_losses.append(float(loss.detach()))
        loss_curve.append(float(np.mean(batch_losses)))
        epoch_states.append({name: p.detach().half().cpu()
                             for name, p in state["shared"].named_parameters()
                             if p.requires_grad})
        if progress_fn is not None:
            progress_fn(epoch, epochs, loss_curve[-1])

    return {"loss_curve": loss_curve, "epoch_states": epoch_states}


def average_states(epoch_states):
    """Element-wise mean of the per-epoch trainable parameters, in full precision.

    This is the weight averaging of Section 3.3: rather than keeping the final
    weights, FOCUS averages the parameters saved after each epoch into one
    adapted model, in the spirit of stochastic weight averaging.  The averaged
    model produces the embeddings in a single forward pass, and no stopping
    epoch has to be chosen.
    """
    import torch
    if not epoch_states:
        raise ValueError("no epoch states to average")
    keys = epoch_states[0].keys()
    return {k: torch.stack([sd[k].float() for sd in epoch_states]).mean(dim=0)
            for k in keys}


def load_averaged(state, averaged):
    """Load averaged trainable parameters into the shared module, in place."""
    state["shared"].load_state_dict(averaged, strict=False)


def score_ft(state, X_test, ks=DEFAULT_KS, per_block=True):
    """Embed reference and test rows at the current weights and score them.

    The kNN reference set is the whole reference set in query role: each row
    through its own fold engine.  Test rows are embedded against the full
    reference set.

    Returns ``scores_by_k`` and ``cdist`` (squared distance to the fixed center,
    the quantity the loss itself minimizes) always, and when ``per_block`` is
    set also ``ctx_by_block`` / ``test_by_block``: the per-block embeddings for
    all 24 blocks, from the same capture forwards.  The paper's readout takes
    blocks ``READOUT_BLOCKS`` out of those and hands them to
    ``adtabpfn.methods.readout.multi_block_score``.
    """
    import torch

    X_ctx, center = state["X_ctx"], state["center"]
    folds, fold_engines = state["folds"], state["fold_engines"]
    n = X_ctx.shape[0]
    dim = int(center.shape[0])

    ctx_emb = np.empty((n, dim), dtype=np.float32)
    for eng, fold in zip(fold_engines, folds):
        ctx_emb[fold] = _forward_embeddings(eng, X_ctx[fold], grad=False).float().cpu().numpy()
    test_emb = _forward_embeddings(state["full_engine"], X_test,
                                   grad=False).float().cpu().numpy()

    scores_by_k = run_raw_knn(ctx_emb, test_emb, ks=ks)
    test_t = torch.from_numpy(test_emb)
    cdist = ((test_t - center.cpu()) ** 2).sum(dim=1).numpy()

    result = {"scores_by_k": scores_by_k, "cdist": cdist}
    if per_block:
        shared = state["shared"]
        n_blocks = len(shared.icl_blocks)
        ctx_by_block = {b: np.empty((n, dim), dtype=np.float32) for b in range(n_blocks)}
        for eng, fold in zip(fold_engines, folds):
            per_b, _ = _forward_with_layer_capture(eng, shared, X_ctx[fold])
            for b, arr in per_b.items():
                ctx_by_block[b][fold] = arr
        test_by_block, _ = _forward_with_layer_capture(state["full_engine"], shared, X_test)
        result["ctx_by_block"] = ctx_by_block
        result["test_by_block"] = test_by_block
    return result
