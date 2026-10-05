"""DTE-Categorical: diffusion-time estimation, the classification variant.

A re-implementation of the authors' public code (``diffusion/dte.py``'s
``DTECategorical`` and ``run.py`` in github.com/vicliv/DTE).  The categorical
variant is the authors' recommended speed/accuracy operating point, and the
hyperparameters below are their defaults, which is what their ``run.py``
actually runs: it instantiates every model with no overrides.

  hidden = [256, 512, 256], ReLU, dropout 0.5 applied after the second and third
  hidden layers only and not the first (an easy-to-miss asymmetry in their
  ``MLP.forward``), Adam with lr 1e-4 and weight decay 5e-4, batch size 64,
  400 epochs, T = 400 diffusion steps, 7 bins.

Mechanism.  Training is self-supervised on the reference set; labels are never
used.  Each step samples a uniform random timestep per row, noises the row as
``x_noisy = x_0 + sqrt(1 - alphas_cumprod[t]) * N(0, 1)`` (variance-only
noising, not DDPM's mean-shrinking form, matching their ``forward_noise`` default
of ``drift=False``), and trains an MLP to classify which timestep bin ``t`` fell
into.  At inference the score is the *expected* bin index under the softmax
output, not the argmax, giving a smooth continuous score.  A higher score means
the model had to assume more noise was already present to explain the sample,
that is, the sample sits farther from the reference distribution.

``model(x)`` returns softmaxed probabilities, and the original applies
``nn.CrossEntropyLoss`` to them, which applies a softmax again.  This
implementation reproduces that behaviour, so the baseline matches the method as
published.

Determinism.  The original relies on ambient global torch and DataLoader RNG
state.  This implementation seeds a local ``torch.Generator`` for weight
initialization and batch shuffling from the ``seed`` argument, so two calls with
the same seed are identical and never depend on what ran before them in the same
process.
"""

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

HIDDEN_SIZES = [256, 512, 256]
EPOCHS = 400
BATCH_SIZE = 64
LR = 1e-4
WEIGHT_DECAY = 5e-4
T = 400
NUM_BINS = 7
BETA_0 = 1e-4
BETA_T = 1e-2


class _MLP(nn.Module):
    def __init__(self, in_dim, hidden_sizes=HIDDEN_SIZES, num_bins=NUM_BINS):
        super().__init__()
        sizes = [in_dim] + list(hidden_sizes)
        self.layers = nn.ModuleList(
            nn.Linear(sizes[i - 1], sizes[i]) for i in range(1, len(sizes))
        )
        self.layers.append(nn.Linear(sizes[-1], num_bins))
        self.activation = nn.ReLU()
        self.drop = nn.Dropout(p=0.5)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.activation(self.layers[0](x))
        for layer in self.layers[1:-1]:
            x = self.activation(layer(x))
            x = self.drop(x)
        return self.softmax(self.layers[-1](x))


def _binning(t, T=T, num_bins=NUM_BINS):
    return torch.clamp(torch.floor(t * num_bins / T), 0, num_bins - 1).long()


def run_dte_categorical(X_train, X_test, seed, epochs=EPOCHS, batch_size=BATCH_SIZE,
                         lr=LR, weight_decay=WEIGHT_DECAY, T=T, num_bins=NUM_BINS,
                         device="cpu"):
    """Fit DTE-Categorical on X_train (unsupervised), return anomaly scores for X_test
    (higher = more anomalous)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(seed)

    betas = torch.linspace(BETA_0, BETA_T, T)
    alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
    sqrt_one_minus_ac = torch.sqrt(1.0 - alphas_cumprod)

    model = _MLP(X_train.shape[1], num_bins=num_bins).to(device)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    X_train_t = torch.from_numpy(X_train).float()
    loader = DataLoader(X_train_t, batch_size=batch_size, shuffle=True, drop_last=False,
                         generator=gen)

    model.train()
    for _ in range(epochs):
        for x in loader:
            x = x.to(device)
            optimizer.zero_grad()

            t = torch.randint(0, T, (x.shape[0],), generator=gen).long()
            noise = torch.randn(x.shape, generator=gen).to(device)
            sqrt_1m_ac_t = sqrt_one_minus_ac[t].unsqueeze(1).to(device)
            x_noisy = (x + sqrt_1m_ac_t * noise).float()

            probs = model(x_noisy)
            target = _binning(t, T=T, num_bins=num_bins).to(device)
            # `model(x)` returns softmaxed probabilities (see `_MLP.forward`) and the
            # original applies `nn.CrossEntropyLoss` to them, which applies a softmax
            # again. Reproduced as published, so the baseline is the published method.
            loss = nn.functional.cross_entropy(probs, target)

            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        X_test_t = torch.from_numpy(X_test).float().to(device)
        probs = model(X_test_t)
        bin_index = torch.arange(num_bins, dtype=torch.float32, device=device)
        scores = (probs @ bin_index).cpu().numpy()

    return scores
