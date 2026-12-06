"""The ReLU output model of Elhage et al. (2022), "Toy Models of Superposition", section
"Demonstrating Superposition" (https://transformer-circuits.pub/2022/toy_model/), extended
with correlated feature groups (Elhage et al. 2022, "Superposition and Correlation") and
hierarchical parent-child features (Chanin et al. 2024, arXiv:2409.14507) to test H3 and H8.

    h = W x,   x' = ReLU(W^T h + b),   L = sum_x sum_i I_i (x_i - x'_i)^2

`n` features are squeezed into `m < n` hidden dimensions. In the independent setup, feature i is
0 with probability S (the sparsity) and otherwise uniform on [0, 1]; its importance is
I_i = decay^i. The paper's basic experiment is n = 20, m = 5, I_i = 0.7^i. With `relu: false`
this is the paper's linear model (x' = W^T W x + b).

Structured feature distributions (optional `structure` parameter):
- `correlated`: features form `n_groups` adjacent groups; every feature in a group switches on
  together with probability `p_active` (Elhage et al. 2022, correlated features).
- `hierarchical`: the first `n_groups` features are parents, and feature i >= n_groups is a
  mutually exclusive child of parent `i % n_groups` (Chanin et al. 2024; Bussmann et al. 2025).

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


def group_ids(n_features: int, structure: str = "independent", n_groups: int = 10) -> np.ndarray:
    """Group membership per feature (used to compare within-group vs across-group interference)."""
    if structure == "hierarchical":
        return np.arange(n_features) % n_groups
    group_size = max(1, n_features // n_groups)
    return np.arange(n_features) // group_size


def sample(
    n: int,
    n_features: int,
    p_active: float,
    gen: torch.Generator,
    structure: str = "independent",
    n_groups: int = 10,
    child_prob: float = 0.85,
) -> torch.Tensor:
    """`n` inputs of `n_features` features.
    - `independent`: each feature is U(0, 1) with prob `p_active`, else 0.
    - `correlated`: `n_groups` adjacent groups switch on together with prob `p_active`.
    - `hierarchical`: `n_groups` parents switch on with prob `p_active`; an active parent
      triggers one mutually exclusive child (feature `k * n_groups + p`) with prob `child_prob`.
    """
    if structure == "correlated":
        group_size = n_features // n_groups
        gates = (torch.rand(n, n_groups, generator=gen) < p_active).repeat_interleave(
            group_size, dim=1
        )
        if gates.shape[1] < n_features:
            pad = torch.rand(n, n_features - gates.shape[1], generator=gen) < p_active
            gates = torch.cat([gates, pad], dim=1)
        return torch.rand(n, n_features, generator=gen) * gates
    if structure == "hierarchical":
        x = torch.zeros(n, n_features)
        parents_on = torch.rand(n, n_groups, generator=gen) < p_active
        x[:, :n_groups] = (0.4 + 0.6 * torch.rand(n, n_groups, generator=gen)) * parents_on
        n_children = (n_features - n_groups) // n_groups
        for g in range(n_groups):
            has_child = parents_on[:, g] & (torch.rand(n, generator=gen) < child_prob)
            if has_child.any():
                which = torch.randint(0, n_children, (n,), generator=gen)
                mag = 0.4 + 0.6 * torch.rand(n, generator=gen)
                for c in range(n_children):
                    idx = n_groups + c * n_groups + g
                    mask = has_child & (which == c)
                    x[mask, idx] = mag[mask]
        return x
    x = torch.rand(n, n_features, generator=gen)
    return x * (torch.rand(n, n_features, generator=gen) < p_active)


def importance(n_features: int, decay: float) -> torch.Tensor:
    return decay ** torch.arange(n_features, dtype=torch.float32)


def geometry(
    W: np.ndarray, represented_norm: float = 0.5, groups: np.ndarray | None = None
) -> dict:
    """The paper's read-outs of W (columns = features):

    norm_i         ||W_i||: is feature i represented?
    interference_i sum_{j != i} (W_i_hat . W_j)^2: 0 = orthogonal to every other feature,
                   >= 1 = other features can activate its direction as strongly as itself
    dimensionality D_i = ||W_i||^2 / sum_j (W_i_hat . W_j)^2 (1 = own dimension, 1/2 = antipodal)
    within/across  mean (W_i_hat . W_j)^2 over represented pairs in the same / different groups
    """
    norm = np.linalg.norm(W, axis=0)
    unit = W / np.maximum(norm, 1e-12)
    overlap = (unit.T @ W) ** 2  # [i, j] = (W_i_hat . W_j)^2
    interference = overlap.sum(1) - np.diag(overlap)
    rep = norm > represented_norm
    g = group_ids(W.shape[1]) if groups is None else np.asarray(groups)
    same = (g[:, None] == g[None, :]) & ~np.eye(W.shape[1], dtype=bool)
    diff = g[:, None] != g[None, :]
    rep_pair = rep[:, None] & rep[None, :]
    within = float(overlap[same & rep_pair].mean()) if (same & rep_pair).any() else 0.0
    across = float(overlap[diff & rep_pair].mean()) if (diff & rep_pair).any() else 0.0
    return {
        "norm": norm,
        "interference": interference,
        "dimensionality": norm**2 / np.maximum(overlap.sum(1), 1e-12),
        "n_represented": int(rep.sum()),
        "dims_per_feature": float(W.shape[0] / (norm**2).sum()),  # D* = m / ||W||_F^2
        "within_interference": within,
        "across_interference": across,
    }


def fit(params: dict, data: dict, training: dict) -> tuple[dict, dict]:
    """Train `n_runs` seeds. Returns the model bundle (weights per seed, settings) and the
    training history `{"runs": [{"loss": [...]}, ...]}`."""
    n = params.get("n_features", data["n_features"])
    m = params.get("n_hidden", data["n_hidden"])
    decay = params.get("importance_decay", data["importance_decay"])
    structure = params.get("structure", "independent")
    n_groups = params.get("n_groups", 10)
    child_prob = params.get("child_prob", 0.85)
    imp = importance(n, decay)
    runs, weights = [], []
    for r in range(training["n_runs"]):
        gen = seed_everything(params["seed"] + r)
        model = ToyModel(n, m, relu=params.get("relu", True))
        hist = train(
            model,
            lambda _g=gen: sample(
                training["batch_size"],
                n,
                params["p_active"],
                _g,
                structure=structure,
                n_groups=n_groups,
                child_prob=child_prob,
            ),
            lambda mod, x: (imp.to(x.device) * (x - mod(x)) ** 2).sum(1).mean(),
            steps=training["steps"],
            lr=training["lr"],
        )
        runs.append(hist)
        weights.append({k: v.detach().numpy().copy() for k, v in model.state_dict().items()})
    bundle = {
        "kind": "toy",
        "weights": weights,  # one {"W": (m, n), "b": (n,)} per seed
        "config": {
            **data,
            **params,
            "n_features": n,
            "n_hidden": m,
            "importance_decay": decay,
            "structure": structure,
            "n_groups": n_groups,
            "n_params": n_params(model),
        },
    }
    return bundle, {"runs": runs}
