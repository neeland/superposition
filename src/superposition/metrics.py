"""Scoring rules shared by the pipelines."""

from __future__ import annotations

import numpy as np


def explained_variance(h: np.ndarray, h_hat: np.ndarray) -> float:
    """1 - residual variance / total variance, over all coordinates (1 = perfect)."""
    return float(1 - ((h - h_hat) ** 2).sum() / ((h - h.mean(0)) ** 2).sum())


def max_cosine(D: np.ndarray, W: np.ndarray) -> np.ndarray:
    """For each true feature direction (column of W), the largest |cosine| to any dictionary
    direction (column of D). 1 = that feature has its own dictionary direction."""
    unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=0), 1e-12)  # noqa: E731
    return np.abs(unit(W).T @ unit(D)).max(1)


def mcc(D: np.ndarray, W: np.ndarray) -> float:
    """Mean max cosine similarity: `max_cosine` averaged over the true features."""
    return float(max_cosine(D, W).mean())


def cross_seed_mcc(
    dictionaries: list[np.ndarray],
    alive_masks: list[np.ndarray] | None = None,
    threshold: float = 0.9,
) -> tuple[float, float]:
    """Dictionary consistency across random seeds (Paulo & Belrose 2025, arXiv:2501.16615).
    Returns (mean symmetric MCC, mean shared-feature fraction with |cos| >= threshold)
    over all pairs of seeds among alive latents. Single-seed models return (1.0, 1.0)."""
    if len(dictionaries) < 2:
        return 1.0, 1.0
    mccs, shared = [], []
    for i in range(len(dictionaries)):
        Di = dictionaries[i] if alive_masks is None else dictionaries[i][:, alive_masks[i]]
        if Di.shape[1] == 0:
            continue
        for j in range(i + 1, len(dictionaries)):
            Dj = dictionaries[j] if alive_masks is None else dictionaries[j][:, alive_masks[j]]
            if Dj.shape[1] == 0:
                continue
            c_ij = max_cosine(Dj, Di)
            c_ji = max_cosine(Di, Dj)
            mccs.append(0.5 * (float(c_ij.mean()) + float(c_ji.mean())))
            shared.append(
                0.5 * (float((c_ij >= threshold).mean()) + float((c_ji >= threshold).mean()))
            )
    if not mccs:
        return 0.0, 0.0
    return float(np.mean(mccs)), float(np.mean(shared))


def support_entropy_bits(f: np.ndarray, eps: float = 1e-6) -> float:
    """Binary activation-support entropy sum_j H_b(P(|f_j| > eps)) in bits: the rate term
    to specify which latents fire on an input (Ayonrinde et al. 2024, arXiv:2410.11179)."""
    p = np.clip((np.abs(f) > eps).mean(axis=0), 1e-9, 1.0 - 1e-9)
    h = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    return float(h.sum())


def feature_absorption(
    D: np.ndarray,
    f: np.ndarray,
    x: np.ndarray,
    W: np.ndarray,
    n_parents: int,
    represented_norm: float = 0.5,
) -> dict:
    """Measure feature absorption on hierarchical features (Chanin et al. 2024, arXiv:2409.14507).

    Parents are indices 0..n_parents-1; feature i >= n_parents is a child of parent i % n_parents.
    For each represented parent p, find the latent j*(p) most aligned with W_p. On inputs where
    a child of p fires (so parent p is also active), `absorption_rate` is the fraction of inputs
    where j*(p) fails to fire above 10% of its median parent-only magnitude.
    """
    rep = np.linalg.norm(W, axis=0) > represented_norm
    unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=0), 1e-12)  # noqa: E731
    cos = np.abs(unit(W).T @ unit(D))  # (n_features, n_latents)
    p_rep = [p for p in range(n_parents) if rep[p]]
    c_rep = [i for i in range(n_parents, W.shape[1]) if rep[i]]
    rates = []
    for p in p_rep:
        j_star = int(np.argmax(cos[p]))
        children = [i for i in range(n_parents, W.shape[1]) if i % n_parents == p]
        child_on = (x[:, children] > 0).any(axis=1)
        parent_only = (x[:, p] > 0) & ~child_on
        if not child_on.any():
            continue
        act = np.abs(f[:, j_star])
        if parent_only.any() and np.median(act[parent_only]) > 1e-6:
            thr = 0.1 * float(np.median(act[parent_only]))
            rates.append(float((act[child_on] <= thr).mean()))
        else:
            # Parent latent fails to fire even when parent is active alone: fully absorbed/missing
            rates.append(float((act[child_on] <= 1e-6).mean()))
    return {
        "parent_mcc": float(cos[p_rep].max(1).mean()) if p_rep else 0.0,
        "child_mcc": float(cos[c_rep].max(1).mean()) if c_rep else 0.0,
        "absorption_rate": float(np.mean(rates)) if rates else 0.0,
        "per_parent_absorption": rates,
    }


def mean_sd(values: list[float]) -> tuple[float, float]:
    """Mean and sample sd over seeds (sd 0 for a single run)."""
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def to_mlflow(metrics: dict[str, float]) -> dict[str, dict]:
    """Shape a flat metric dict for kedro-mlflow's MlflowMetricsHistoryDataset."""
    return {k: {"value": float(v), "step": 0} for k, v in metrics.items() if v is not None}
