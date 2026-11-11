"""Sparse autoencoders: dictionaries of a network's activations.

    f = enc(h - b_d),   h' = D f + b_d,   columns of D have unit norm

- `relu`  : f = ReLU(.), loss = MSE + l1 * ||f||_1. Bricken et al. (2023), "Towards
            Monosemanticity" (https://transformer-circuits.pub/2023/monosemantic-features).
- `topk`  : f keeps the k largest pre-activations, loss = MSE. Gao et al. (2024), "Scaling
            and evaluating sparse autoencoders" (arXiv:2406.04093).
- `neurons`: no training. The dictionary is the network's own basis (D = I, f = h): the
            alternative Cammarata (2026), "Neural Networks Are Already Clean", argues for.

They are trained on the hidden activations of a toy model whose true feature directions are
known (the columns of its W), so recovery is scored against ground truth (`score`), which no
language model offers.

Deviations: no dead-latent resampling (Bricken) and no auxiliary loss (Gao): the dictionaries
here have tens of latents and `dead_fraction` is reported instead.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from superposition.metrics import explained_variance, max_cosine, mcc
from superposition.models import toy
from superposition.models.torch_utils import n_params, seed_everything, train


class SAE(nn.Module):
    def __init__(self, d_in: int, n_latents: int, kind: str, k: int | None = None):
        super().__init__()
        self.kind, self.k = kind, k
        self.enc = nn.Linear(d_in, n_latents)
        self.D = nn.Parameter(torch.randn(d_in, n_latents))  # decoder, one column per latent
        self.b_d = nn.Parameter(torch.zeros(d_in))
        self.normalise()
        self.enc.weight.data = self.D.data.T.clone()  # tied initialisation (Gao 2024)

    @torch.no_grad()
    def normalise(self) -> None:
        """Unit-norm decoder columns, so the L1 penalty cannot be dodged by shrinking f."""
        self.D.data /= self.D.data.norm(dim=0, keepdim=True).clamp_min(1e-12)

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        pre = self.enc(h - self.b_d)
        if self.kind == "topk":
            top = pre.topk(self.k, dim=-1)
            return torch.zeros_like(pre).scatter(-1, top.indices, torch.relu(top.values))
        return torch.relu(pre)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(h)
        return f @ self.D.T + self.b_d, f


def activations(toy_bundle: dict, p_active: float, n: int, seed: int) -> dict:
    """Inputs x, hidden activations h = W x and the true feature directions W of the first
    seed of a fitted toy model. `p_active` may differ from training (a covariate shift)."""
    w = toy_bundle["weights"][0]
    x = toy.sample(n, w["W"].shape[1], p_active, seed_everything(seed)).numpy()
    return {"x": x, "h": x @ w["W"].T, "W": w["W"]}


def encode(model: dict, h: np.ndarray) -> np.ndarray:
    """Latent activations of a fitted dictionary bundle (first seed) on activations h."""
    if model["config"]["kind"] == "neurons":
        return h
    sae = _load(model, 0)
    with torch.no_grad():
        return sae.encode(torch.as_tensor(h, dtype=torch.float32)).numpy()


def _load(model: dict, run: int) -> SAE:
    c = model["config"]
    sae = SAE(c["d_in"], c["n_latents"], c["kind"], c.get("k"))
    sae.load_state_dict({k: torch.as_tensor(v) for k, v in model["weights"][run].items()})
    return sae


def score(D: np.ndarray, f: np.ndarray, h: np.ndarray, h_hat: np.ndarray, W: np.ndarray) -> dict:
    """Reconstruction, sparsity and ground-truth recovery of one dictionary."""
    represented = np.linalg.norm(W, axis=0) > 0.5  # only features the toy model kept
    return {
        "explained_variance": explained_variance(h, h_hat),
        "l0": float((f > 0).sum(1).mean()),  # latents active per input
        "dead_fraction": float((f.max(0) <= 0).mean()),
        "mcc": mcc(D, W[:, represented]),  # mean max |cosine| to each true feature
        "per_feature": max_cosine(D, W[:, represented]).tolist(),  # the terms of that mean
    }


def fit(params: dict, acts: dict, training: dict) -> tuple[dict, dict, dict]:
    """Fit `n_runs` seeds on `acts["h"]`. Returns (bundle, history, per-seed scores)."""
    h_all = torch.as_tensor(acts["h"], dtype=torch.float32)
    n_test = len(h_all) // 5  # last 20% held out for the scores
    h, h_test = h_all[:-n_test], h_all[-n_test:]
    d_in, kind = h.shape[1], params["kind"]
    if kind == "neurons":  # the network's own basis: nothing to train
        s = score(np.eye(d_in), h_test.numpy(), h_test.numpy(), h_test.numpy(), acts["W"])
        config = {"kind": kind, "d_in": d_in, "n_latents": d_in, "n_params": 0}
        return (
            {"kind": "sae", "weights": [], "config": config},
            {"runs": []},
            {"runs": [s]},
        )
    runs, weights, scores = [], [], []
    for r in range(training["n_runs"]):
        gen = seed_everything(params["seed"] + r)
        sae = SAE(d_in, params["n_latents"], kind, params.get("k"))

        def loss_fn(mod, hb):
            h_hat, f = mod(hb)
            return ((hb - h_hat) ** 2).sum(1).mean() + params.get("l1", 0.0) * f.sum(1).mean()

        runs.append(
            train(
                sae,
                lambda: h[torch.randint(len(h), (training["batch_size"],), generator=gen)],  # noqa: B023
                loss_fn,
                steps=training["steps"],
                lr=training["lr"],
                after_step=sae.normalise,
            )
        )
        with torch.no_grad():
            h_hat, f = sae(h_test)
        scores.append(
            score(
                sae.D.detach().numpy(),
                f.numpy(),
                h_test.numpy(),
                h_hat.numpy(),
                acts["W"],
            )
        )
        weights.append({k: v.detach().numpy().copy() for k, v in sae.state_dict().items()})
    config = {**params, "d_in": d_in, "n_params": n_params(sae)}
    return (
        {"kind": "sae", "weights": weights, "config": config},
        {"runs": runs},
        {"runs": scores},
    )
