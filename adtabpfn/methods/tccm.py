"""TCCM: time-conditioned contraction matching, a one-step flow-matching detector.

A re-implementation of the authors' public code (``FMAD/FlowMatchingAD.py`` and
``FMAD/functions.py`` in github.com/ZhongLIFR/TCCM-NIPS).

Architecture.  A sinusoidal time embedding of width 128 (standard sin/cos
encoding, ``max_period`` 10000) concatenated with the input, then a three-layer
MLP: ``Linear(input_dim + 128, 256) -> ReLU -> Linear(256, 256) -> ReLU ->
Linear(256, input_dim)``.

Training is self-supervised on the reference set.  Each step samples ``t ~
Uniform(0, 1)`` per row, predicts ``f(x, t)``, and minimizes ``MSE(f(x, t), -x)``
with Adam.  That target is the authors' own contraction vector, trained directly
against ``dx/dt = -x``; there is no noised-input reconstruction step, unlike
DTE.  At inference ``t`` is fixed to 1 and the score is ``||f(x, 1) + x||_2``,
their own decision function.

Per-dataset hyperparameters.  The authors' repository selects epochs and batch
size from a hardcoded per-dataset-name lookup table
(``determine_FMAD_hyperparameters``); the learning rate is always 0.005 while
epochs range from 1 to 5000.  That table is ported here as an ordered
first-match-wins substring lookup preserving their exact ``elif`` order, which is
load-bearing: "annthyroid" is tested before the more general "thyroid", and
"cardiotocography" before "cardio", so a name matching both resolves to the more
specific entry.  The test suite checks that all 47 dataset names resolve to
exactly one entry under that order.  The table is used as published; nothing is
recomputed at run time.

One deliberate deviation from the published protocol, for cross-method
comparability: the detector reads this project's shared MinMax [-1, 1] features
rather than TCCM's own z-scoring default, exactly as every other compared method
does.

Determinism.  The original relies on ambient global torch RNG state; this port
seeds a local ``torch.Generator`` for weight initialization and batch shuffling
from the ``seed`` argument.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

TIME_EMBED_DIM = 128
LR = 0.005

# Ordered (substring, epochs, batch_size), first match wins -- exact order from
# FMAD/functions.py:determine_FMAD_hyperparameters. lr is always 0.005 in their table.
_HYPERPARAM_TABLE = [
    ("census", 5, 1024),
    ("backdoor", 200, 1024),
    ("campaign", 50, 1024),
    ("mnist", 500, 512),
    ("speech", 500, 512),
    ("optdigits", 2000, 512),
    ("spambase", 5000, 512),
    ("musk", 5, 512),
    ("internetads", 50, 512),
    ("donors", 30, 1024),
    ("http", 100, 1024),
    ("cover", 10, 1024),
    ("fraud", 75, 1024),
    ("skin", 110, 1024),
    ("celeba", 2, 1024),
    ("smtp", 2, 1024),
    ("aloi", 100, 1024),
    ("shuttle", 200, 1024),
    ("magic.gamma", 10, 1024),
    ("mammography", 20, 1024),
    ("annthyroid", 2000, 512),
    ("pendigits", 1000, 512),
    ("satellite", 10, 512),
    ("landsat", 6, 512),
    ("satimage-2", 5, 512),
    ("pageblocks", 1800, 512),
    ("wilt", 20, 512),
    ("thyroid", 10, 512),
    ("waveform", 580, 512),
    ("cardiotocography", 1, 512),
    ("fault", 5000, 512),
    ("cardio", 2000, 512),
    ("letter", 50, 512),
    ("yeast", 130, 512),
    ("vowels", 20, 512),
    ("pima", 5, 512),
    ("breastw", 1, 512),
    ("wdbc", 2, 512),
    ("ionosphere", 10, 512),
    ("stamps", 200, 512),
    ("vertebral", 25, 512),
    ("wbc", 1, 512),
    ("glass", 200, 512),
    ("wpbc", 6, 512),
    ("lymphography", 3, 512),
    ("wine", 20, 512),
    ("hepatitis", 1, 512),
]


def dataset_hyperparameters(dataset_name):
    """Returns (epochs, batch_size, lr) for a dataset, replicating
    determine_FMAD_hyperparameters's exact first-match substring lookup."""
    name = dataset_name.lower()
    for key, epochs, batch_size in _HYPERPARAM_TABLE:
        if key in name:
            return epochs, batch_size, LR
    raise ValueError(
        f"TCCM has no hyperparameter table entry for dataset {dataset_name!r} -- "
        f"the lookup must resolve explicitly, never silently default."
    )


class _SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim, max_period=10000):
        super().__init__()
        half_dim = dim // 2
        freq = torch.exp(
            -math.log(max_period) * torch.arange(0, half_dim, dtype=torch.float32) / half_dim
        )
        self.register_buffer("freq", freq)

    def forward(self, t):
        t = t.view(-1, 1)
        args = t * self.freq
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class _FlowMatching(nn.Module):
    def __init__(self, input_dim, time_embed_dim=TIME_EMBED_DIM):
        super().__init__()
        self.time_embedding = _SinusoidalTimeEmbedding(time_embed_dim)
        self.model = nn.Sequential(
            nn.Linear(input_dim + time_embed_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, input_dim),
        )

    def forward(self, x, t):
        t_emb = self.time_embedding(t)
        return self.model(torch.cat([x, t_emb], dim=1))


def run_tccm(X_train, X_test, seed, dataset, device="cpu",
             epochs=None, batch_size=None, lr=None):
    """Fit TCCM on X_train (unsupervised), return anomaly scores for X_test
    (higher = more anomalous). `dataset` selects the per-dataset (epochs, batch_size, lr)
    from the authors' published hyperparameter table; the table values are used unless
    explicitly overridden (override exists only for fast tests, never for a real run)."""
    table_epochs, table_batch_size, table_lr = dataset_hyperparameters(dataset)
    epochs = table_epochs if epochs is None else epochs
    batch_size = table_batch_size if batch_size is None else batch_size
    lr = table_lr if lr is None else lr

    gen = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(seed)

    model = _FlowMatching(input_dim=X_train.shape[1]).to(device)
    optimizer = Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    X_train_t = torch.from_numpy(X_train).float()
    loader = DataLoader(X_train_t, batch_size=batch_size, shuffle=True, drop_last=False,
                         generator=gen)

    model.train()
    for _ in range(epochs):
        for x in loader:
            x = x.to(device)
            optimizer.zero_grad()
            t = torch.rand(x.shape[0], 1, generator=gen).to(device)
            f_xt = model(x, t)
            loss = criterion(f_xt, -x)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        X_test_t = torch.from_numpy(X_test).float().to(device)
        t = torch.ones(X_test_t.shape[0], 1, device=device, dtype=torch.float32)
        f_xt = model(X_test_t, t)
        scores = torch.norm(f_xt + X_test_t, dim=1).cpu().numpy()

    return scores
