"""The ReLU output model of Elhage et al. (2022), "Toy Models of Superposition", section
"Demonstrating Superposition" (https://transformer-circuits.pub/2022/toy_model/).

    h = W x,   x' = ReLU(W^T h + b),   L = sum_x sum_i I_i (x_i - x'_i)^2

`n` features are squeezed into `m < n` hidden dimensions. Feature i is 0 with probability S
(the sparsity) and otherwise uniform on [0, 1]; its importance is I_i = decay^i. The paper's
basic experiment is n = 20, m = 5, I_i = 0.7^i. With `relu: false` this is the paper's linear
model (x' = W^T W x + b).

Deviations, with reasons. The article's text states no optimiser, learning rate, batch size or
step count, so those are ours (`conf/base/parameters_toy.yml`), chosen so the loss has
flattened. "Represented" needs a threshold on ||W_i||: the paper says ||W_i||^2 is about 1 when
a feature is represented and about 0 when it is not; we use ||W_i|| > 0.5 (`represented_norm`).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from superposition.models.torch_utils import n_params, seed_everything, train


class ToyModel(nn.Module):
    """W: (m, n) embedding of n features in m dimensions, tied for the read-out; b: (n,)."""

    def __init__(self, n_features: int, n_hidden: int, relu: bool = True):
        super().__init__()
        self.W = nn.Parameter(torch.empty(n_hidden, n_features))
        nn.init.xavier_normal_(self.W)
        self.b = nn.Parameter(torch.zeros(n_features))
        self.relu = relu

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.W.T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.hidden(x) @ self.W + self.b
        return torch.relu(out) if self.relu else out


def sample(n: int, n_features: int, p_active: float, gen: torch.Generator) -> torch.Tensor:
    """`n` inputs: each feature is uniform on [0, 1] with probability `p_active` (= 1 - S),
    else 0, independently."""
    x = torch.rand(n, n_features, generator=gen)
    return x * (torch.rand(n, n_features, generator=gen) < p_active)


def importance(n_features: int, decay: float) -> torch.Tensor:
    return decay ** torch.arange(n_features, dtype=torch.float32)


def geometry(W: np.ndarray, represented_norm: float = 0.5) -> dict:
    """The paper's read-outs of W (columns = features):

    norm_i         ||W_i||: is feature i represented?
    interference_i sum_{j != i} (W_i_hat . W_j)^2: 0 = orthogonal to every other feature,
                   >= 1 = other features can activate its direction as strongly as itself
    dimensionality D_i = ||W_i||^2 / sum_j (W_i_hat . W_j)^2 (1 = own dimension, 1/2 = antipodal)
    """
    norm = np.linalg.norm(W, axis=0)
    unit = W / np.maximum(norm, 1e-12)
    overlap = (unit.T @ W) ** 2  # [i, j] = (W_i_hat . W_j)^2
    interference = overlap.sum(1) - np.diag(overlap)
    return {
        "norm": norm,
        "interference": interference,
        "dimensionality": norm**2 / np.maximum(overlap.sum(1), 1e-12),
        "n_represented": int((norm > represented_norm).sum()),
        "dims_per_feature": float(W.shape[0] / (norm**2).sum()),  # D* = m / ||W||_F^2
    }


def fit(params: dict, data: dict, training: dict) -> tuple[dict, dict]:
    """Train `n_runs` seeds. Returns the model bundle (weights per seed, settings) and the
    training history `{"runs": [{"loss": [...]}, ...]}`."""
    n, m = data["n_features"], data["n_hidden"]
    imp = importance(n, data["importance_decay"])
    runs, weights = [], []
    for r in range(training["n_runs"]):
        gen = seed_everything(params["seed"] + r)
        model = ToyModel(n, m, relu=params.get("relu", True))
        hist = train(
            model,
            lambda: sample(training["batch_size"], n, params["p_active"], gen),  # noqa: B023
            lambda mod, x: (imp.to(x.device) * (x - mod(x)) ** 2).sum(1).mean(),
            steps=training["steps"],
            lr=training["lr"],
        )
        runs.append(hist)
        weights.append({k: v.detach().numpy().copy() for k, v in model.state_dict().items()})
    bundle = {
        "kind": "toy",
        "weights": weights,  # one {"W": (m, n), "b": (n,)} per seed
        "config": {**data, **params, "n_params": n_params(model)},
    }
    return bundle, {"runs": runs}
