"""A vanilla one-layer transformer on modular addition, and the read-outs of its mechanism.

Reproduces the mainline model of Nanda, Chan, Lieberum, Smith & Steinhardt (2023), "Progress
measures for grokking via mechanistic interpretability" (ICLR; arXiv:2301.05217), Section 3:
input "a b =", P = 113, token embeddings d = 128, learned positional embeddings, 4 attention
heads of dimension 32, 512 ReLU MLP neurons, no LayerNorm, untied embed/unembed; 30% of the
113^2 pairs for training, full-batch AdamW, lr 0.001, weight decay 1, 40,000 epochs; test on
every other pair.

Why it is here: the network's features are known (sines and cosines of a few key frequencies),
so "is a neuron clean?" has a ground-truth answer. `single_frequency_fve` is the paper's
Section 4.2 measurement (433 of 512 neurons, 84.6%, have over 85% of their variance explained
by one frequency), and the same score is applied to SAE latents of the same activations.

Deviations, with reasons. float32 (MPS has no float64): the loss floor is about 1e-7 instead
of the paper's, accuracies are unaffected. Adam betas are PyTorch defaults (not stated in the
paper). A neuron's frequency is the best of all 56, not of the paper's 5 key frequencies
(which differ by seed and are an output here).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from superposition.models.torch_utils import device, n_params, seed_everything


class Transformer(nn.Module):
    """Embed -> one attention layer -> one MLP -> unembed, with residual connections."""

    def __init__(self, p: int, d: int, heads: int, d_mlp: int):
        super().__init__()
        self.heads = heads
        self.embed = nn.Embedding(p + 1, d)  # tokens 0..p-1 and "="
        self.pos = nn.Parameter(torch.randn(3, d) / d**0.5)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.mlp_in, self.mlp_out = nn.Linear(d, d_mlp), nn.Linear(d_mlp, d)
        self.unembed = nn.Linear(d, p, bias=False)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits for c at the "=" position, and the MLP neuron activations there."""
        x = self.embed(tokens) + self.pos
        b, t, d = x.shape
        q, k, v = (z.view(b, t, self.heads, -1).transpose(1, 2) for z in self.qkv(x).chunk(3, -1))
        attn = F.scaled_dot_product_attention(q, k, v)  # every position sees all three tokens
        x = x + self.out(attn.transpose(1, 2).reshape(b, t, d))
        neurons = torch.relu(self.mlp_in(x[:, -1]))
        return self.unembed(x[:, -1] + self.mlp_out(neurons)), neurons


def dataset(p: int, train_fraction: float, seed: int):
    """All p^2 inputs "a b =" with labels (a + b) mod p, and a boolean train mask."""
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    tokens = torch.stack([a.flatten(), b.flatten(), torch.full((p * p,), p)], 1)
    labels = (tokens[:, 0] + tokens[:, 1]) % p
    mask = torch.zeros(p * p, dtype=torch.bool)
    mask[torch.randperm(p * p, generator=seed_everything(seed))[: int(train_fraction * p * p)]] = (
        True
    )
    return tokens, labels, mask


def fit(params: dict, data: dict, training: dict) -> tuple[dict, dict]:
    """Train `n_runs` seeds full-batch. The history logs train/test loss and test accuracy
    every `log_every` epochs: the grokking curve."""
    dev, runs, weights = device(), [], []
    for r in range(training["n_runs"]):
        seed = params["seed"] + r
        tokens, labels, mask = (t.to(dev) for t in dataset(data["p"], data["train_fraction"], seed))
        model = Transformer(data["p"], **params["arch"]).to(dev)
        opt = torch.optim.AdamW(
            model.parameters(), lr=training["lr"], weight_decay=params["weight_decay"]
        )
        train_tokens, train_labels = tokens[mask], labels[mask]
        hist = {"loss": [], "test_loss": [], "test_accuracy": []}
        for epoch in range(training["epochs"]):
            loss = F.cross_entropy(model(train_tokens)[0], train_labels)  # training pairs only
            opt.zero_grad()
            loss.backward()
            opt.step()
            if epoch % training["log_every"] == 0 or epoch == training["epochs"] - 1:
                with torch.no_grad():  # the held-out pairs, only when a point is logged
                    test = model(tokens[~mask])[0]
                    hist["loss"].append(float(loss))
                    hist["test_loss"].append(float(F.cross_entropy(test, labels[~mask])))
                    acc = (test.argmax(-1) == labels[~mask]).float().mean()
                    hist["test_accuracy"].append(float(acc))
        runs.append(hist)
        weights.append({k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()})
    config = {**data, **params, "log_every": training["log_every"], "n_params": n_params(model)}
    return {"kind": "transformer", "weights": weights, "config": config}, {"runs": runs}


def neuron_activations(bundle: dict, run: int) -> np.ndarray:
    """(p^2, d_mlp) MLP activations of one seed on every input (a, b), a-major order."""
    c = bundle["config"]
    model = Transformer(c["p"], **c["arch"])
    model.load_state_dict({k: torch.as_tensor(v) for k, v in bundle["weights"][run].items()})
    with torch.no_grad():
        return model(dataset(c["p"], 1.0, 0)[0])[1].numpy()


def single_frequency_fve(acts: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """For each column of `acts` (a function of (a, b)): the largest fraction of its variance
    explained by a degree-2 polynomial of cos/sin(w_k a), cos/sin(w_k b) for one frequency
    w_k = 2 pi k / p, and that k. Nanda et al. (2023), Section 4.2."""
    a, b = (g.flatten() for g in np.meshgrid(np.arange(p), np.arange(p), indexing="ij"))
    centred = acts - acts.mean(0)
    total = np.maximum((centred**2).sum(0), 1e-12)
    best, best_k = np.zeros(acts.shape[1]), np.zeros(acts.shape[1], dtype=int)
    for k in range(1, (p - 1) // 2 + 1):
        w = 2 * np.pi * k / p
        t = [np.cos(w * a), np.sin(w * a), np.cos(w * b), np.sin(w * b)]
        # constant, the four terms, and every product of two of them
        X = np.stack([np.ones_like(t[0]), *t, *[u * v for i, u in enumerate(t) for v in t[i:]]], 1)
        resid = centred - X @ np.linalg.lstsq(X, centred, rcond=None)[0]
        fve = 1 - (resid**2).sum(0) / total
        better = fve > best
        best[better], best_k[better] = fve[better], k
    return best, best_k


def embedding_spectrum(W_E: np.ndarray, p: int) -> np.ndarray:
    """Norm of the embedding's Fourier component at each frequency k = 1..(p-1)/2 (Nanda et
    al. 2023, Figure 3): sparse = the network works in a few key frequencies."""
    x = np.arange(p)
    ks = np.arange(1, (p - 1) // 2 + 1)
    basis = np.concatenate([np.cos(2 * np.pi * np.outer(ks, x) / p),
                            np.sin(2 * np.pi * np.outer(ks, x) / p)]) * np.sqrt(2 / p)  # fmt: skip
    comp = basis @ W_E[:p]  # (2 * n_freq, d)
    return np.sqrt((comp**2).sum(1)[: len(ks)] + (comp**2).sum(1)[len(ks) :])
