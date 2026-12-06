"""Probes: read a concept off activations, in distribution and under covariate shift.

- `dense`  : logistic regression on the full activation vector, the baseline that won in
             Kantamneni et al. (2025), "Are Sparse Autoencoders Useful? A Case Study in Sparse
             Probing" (arXiv:2502.16681) and in Smith et al. (2025), the DeepMind post
             "Negative Results for SAEs on Downstream Tasks".
- `sparse` : k-sparse probe on a dictionary's latents: pick the k latents whose mean
             activation differs most between the classes (the selection both papers use), then
             logistic regression on those k. With the `neurons` dictionary this is the k-sparse
             neuron probe of Gurnee et al. (2023), "Finding Neurons in a Haystack"
             (arXiv:2305.01610).

Here a task is "is true feature j active?", the activations come from a toy model with known
features, and the shifted set makes features denser (more interference). The LM-scale
versions (Gemma-2-9B, Gemma Scope, 113 datasets) are Stage 2 of `docs/plan.md`.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def top_k_by_mean_difference(z: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k columns of z with the largest |mean(z | y=1) - mean(z | y=0)|."""
    diff = np.abs(z[y == 1].mean(0) - z[y == 0].mean(0))
    return np.argsort(-diff)[:k]


def probe_task(train: tuple, tests: dict[str, tuple], k: int | None) -> dict:
    """Fit one probe on (z, y) and return its AUROC on each test set. `k=None` is dense."""
    z, y = train
    cols = np.arange(z.shape[1]) if k is None else top_k_by_mean_difference(z, y, k)
    clf = LogisticRegression(max_iter=1000).fit(z[:, cols], y)
    return {
        name: float(roc_auc_score(yt, clf.decision_function(zt[:, cols])))
        for name, (zt, yt) in tests.items()
    }


def expand_poles(z: np.ndarray) -> np.ndarray:
    """Split each signed unit into its positive and negative poles [ReLU(z), ReLU(-z)],
    matching Cammarata (2026)'s both-poles reading rule for neurons (H4)."""
    return np.concatenate([np.maximum(z, 0.0), np.maximum(-z, 0.0)], axis=1)


def run(params: dict, latents: dict, labels: dict, tasks: list[int]) -> list[dict]:
    """One row per task (true feature j): AUROC in distribution and under shift.
    `latents` / `labels` hold the splits `train`, `test` (in distribution) and `ood`."""
    if params.get("both_poles"):
        latents = {s: expand_poles(z) for s, z in latents.items()}
    rows = []
    for j in tasks:
        y = {s: (labels[s][:, j] > 0).astype(int) for s in labels}
        if any(len(np.unique(v)) < 2 for v in y.values()):
            continue  # a feature that is never (or always) active gives no task
        auc = probe_task(
            (latents["train"], y["train"]),
            {s: (latents[s], y[s]) for s in ("test", "ood")},
            params.get("k"),
        )
        rows.append({"task": j, "auroc_test": auc["test"], "auroc_ood": auc["ood"]})
    return rows
