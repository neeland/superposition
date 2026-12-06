"""Sparse autoencoders and a disentangled beta-VAE baseline: dictionaries of a network's
activations.

    f = enc(h - b_d),   h' = D f + b_d

Dictionary families:
- `neurons`    : no training. The network's own basis (D = I, f = h): Cammarata (2026),
                 "Neural Networks Are Already Clean".
- `beta_vae`   : Gaussian encoder q(z|h) = N(mu, diag(sigma^2)), linear decoder, loss =
                 MSE + beta * KL(q(z|h) || N(0, I)). Alemi et al. (2018), "Fixing a Broken ELBO"
                 (arXiv:1711.00464); Locatello et al. (2019), arXiv:1811.12359. Included as the
                 continuous-bottleneck bridge from disentangled VAE research to SAEs.
- `relu`       : f = ReLU(.), loss = MSE + l1 * ||f||_1, unit-norm columns of D.
                 Bricken et al. (2023), "Towards Monosemanticity".
- `topk`       : per-sample k largest pre-activations, loss = MSE.
                 Gao et al. (2024), arXiv:2406.04093.
- `batch_topk` : batch-level top (B * k) activations during training with an EMA threshold
                 for batch-independent inference. Bussmann, Leask & Nanda (2024),
                 "BatchTopK Sparse Autoencoders" (arXiv:2412.06410).
- `jumprelu`   : discontinuous JumpReLU_theta with rectangle-kernel STE and direct L0 penalty.
                 Rajamanoharan et al. (2024), "Jumping Ahead" (arXiv:2407.14435).
- `matryoshka` : BatchTopK latents trained with nested prefix reconstruction losses over
                 dictionary widths `groups`, forcing inner latents to represent general/parent
                 features without absorption. Bussmann et al. (2025), arXiv:2503.17547.

Deviations, with reasons. No dead-latent resampling (Bricken) and no auxiliary dead-latent
loss (Gao / Bussmann): dictionaries here have tens of latents and `dead_fraction` is reported
directly. For deterministic dictionaries, `coding_bits` estimates MDL rate (Ayonrinde et al.
2024, arXiv:2410.11179) as binary support entropy plus active-value Gaussian-channel bits at
fixed precision sigma_q = 0.05; for `beta_vae` it is the exact KL rate D_KL(q||p) / ln 2.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from superposition.metrics import (
    cross_seed_mcc,
    explained_variance,
    feature_absorption,
    max_cosine,
    mcc,
    support_entropy_bits,
)
from superposition.models import toy
from superposition.models.torch_utils import n_params, seed_everything, train

SIGMA_Q = 0.05  # fixed quantization scale for deterministic MDL rate estimate (bits)


class _HeavisideSTE(torch.autograd.Function):
    """Heaviside step H(z - theta) with rectangle-kernel STE wrt theta (Rajamanoharan 2024)."""

    @staticmethod
    def forward(ctx, z: torch.Tensor, theta: torch.Tensor, bandwidth: float) -> torch.Tensor:
        ctx.save_for_backward(z, theta)
        ctx.bandwidth = bandwidth
        return (z > theta).to(z.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        z, theta = ctx.saved_tensors
        bw = ctx.bandwidth
        rect = ((z - theta).abs() < 0.5 * bw).to(z.dtype) / bw
        return None, -(grad_out * rect).sum(dim=0), None


class _JumpReLUSTE(torch.autograd.Function):
    """JumpReLU_theta(z) = z * H(z - theta) with rectangle-kernel STE (Rajamanoharan 2024)."""

    @staticmethod
    def forward(ctx, z: torch.Tensor, theta: torch.Tensor, bandwidth: float) -> torch.Tensor:
        ctx.save_for_backward(z, theta)
        ctx.bandwidth = bandwidth
        return z * (z > theta).to(z.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        z, theta = ctx.saved_tensors
        bw = ctx.bandwidth
        mask = (z > theta).to(z.dtype)
        rect = ((z - theta).abs() < 0.5 * bw).to(z.dtype) / bw
        grad_z = grad_out * mask
        grad_theta = -(grad_out * theta * rect).sum(dim=0)
        return grad_z, grad_theta, None


class SAE(nn.Module):
    def __init__(
        self,
        d_in: int,
        n_latents: int,
        kind: str,
        k: int | None = None,
        theta_init: float = 0.05,
        bandwidth: float = 0.05,
        groups: list[int] | None = None,
    ):
        super().__init__()
        self.kind, self.k = kind, k
        self.bandwidth = bandwidth
        self.groups = groups or [n_latents]
        self.enc = nn.Linear(d_in, n_latents)
        self.D = nn.Parameter(torch.randn(d_in, n_latents))  # decoder, one column per latent
        self.b_d = nn.Parameter(torch.zeros(d_in))
        self.normalise()
        self.enc.weight.data = self.D.data.T.clone()  # tied initialisation (Gao 2024)
        if kind == "jumprelu":
            self.log_theta = nn.Parameter(torch.full((n_latents,), math.log(theta_init)))
        if kind in ("batch_topk", "matryoshka"):
            self.register_buffer("theta_ema", torch.tensor(0.0))

    @torch.no_grad()
    def normalise(self) -> None:
        """Unit-norm decoder columns, so sparsity penalties cannot be dodged by shrinking f."""
        self.D.data /= self.D.data.norm(dim=0, keepdim=True).clamp_min(1e-12)

    def _batch_topk(self, pre: torch.Tensor) -> torch.Tensor:
        act = torch.relu(pre)
        if not self.training:
            return act * (act > self.theta_ema)
        n_keep = min(act.numel(), max(1, int(round(self.k * act.shape[0]))))
        flat = act.reshape(-1)
        vals, idx = flat.topk(n_keep)
        out = torch.zeros_like(flat).scatter(0, idx, vals).reshape_as(act)
        pos = vals[vals > 0]
        if pos.numel() > 0:
            cur = pos.min().detach()
            if float(self.theta_ema) == 0.0:
                self.theta_ema.copy_(cur)
            else:
                self.theta_ema.mul_(0.99).add_(0.01 * cur)
        return out

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        pre = self.enc(h - self.b_d)
        if self.kind == "topk":
            top = pre.topk(self.k, dim=-1)
            return torch.zeros_like(pre).scatter(-1, top.indices, torch.relu(top.values))
        if self.kind in ("batch_topk", "matryoshka"):
            return self._batch_topk(pre)
        if self.kind == "jumprelu":
            theta = self.log_theta.exp()
            return _JumpReLUSTE.apply(torch.relu(pre), theta, self.bandwidth)
        return torch.relu(pre)

    def decode(self, f: torch.Tensor, width: int | None = None) -> torch.Tensor:
        if width is None:
            return f @ self.D.T + self.b_d
        return f[:, :width] @ self.D[:, :width].T + self.b_d

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(h)
        return self.decode(f), f


class BetaVAE(nn.Module):
    """Linear-decoder beta-VAE: Gaussian bottleneck q(z|h) regularized by beta * KL(q || N(0,I))."""

    def __init__(self, d_in: int, n_latents: int):
        super().__init__()
        self.enc_mu = nn.Linear(d_in, n_latents)
        self.enc_logvar = nn.Linear(d_in, n_latents)
        self.D = nn.Parameter(torch.randn(d_in, n_latents) / math.sqrt(n_latents))
        self.b_d = nn.Parameter(torch.zeros(d_in))

    def encode_dist(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        centered = h - self.b_d
        mu = self.enc_mu(centered)
        logvar = self.enc_logvar(centered).clamp(-6.0, 2.0)
        return mu, logvar

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode_dist(h)
        return mu

    def kl(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(dim=1)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode_dist(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        return z @ self.D.T + self.b_d, z, self.kl(mu, logvar)


def activations(toy_bundle: dict, p_active: float, n: int, seed: int) -> dict:
    """Inputs x, hidden activations h = W x and true feature directions W of the first seed
    of a fitted toy model. Preserves structured distributions (correlated / hierarchical)."""
    w = toy_bundle["weights"][0]
    c = toy_bundle["config"]
    x = toy.sample(
        n,
        w["W"].shape[1],
        p_active,
        seed_everything(seed),
        structure=c.get("structure", "independent"),
        n_groups=c.get("n_groups", 10),
        child_prob=c.get("child_prob", 0.85),
    ).numpy()
    out = {"x": x, "h": x @ w["W"].T, "W": w["W"]}
    if c.get("structure") == "hierarchical":
        out["n_parents"] = c["n_groups"]
    return out


def encode(model: dict, h: np.ndarray) -> np.ndarray:
    """Latent activations of a fitted dictionary bundle (first seed) on activations h."""
    if model["config"]["kind"] == "neurons":
        return h
    mod = _load(model, 0)
    mod.eval()
    with torch.no_grad():
        return mod.encode(torch.as_tensor(h, dtype=torch.float32)).numpy()


def _load(model: dict, run: int) -> nn.Module:
    c = model["config"]
    if c["kind"] == "beta_vae":
        mod: nn.Module = BetaVAE(c["d_in"], c["n_latents"])
    else:
        mod = SAE(
            c["d_in"],
            c["n_latents"],
            c["kind"],
            c.get("k"),
            theta_init=c.get("theta_init", 0.05),
            bandwidth=c.get("bandwidth", 0.05),
            groups=c.get("groups"),
        )
    mod.load_state_dict({k: torch.as_tensor(v) for k, v in model["weights"][run].items()})
    mod.eval()
    return mod


def mdl_bits(f: np.ndarray, eps: float = 1e-6) -> float:
    """Estimated coding rate in bits/input: binary support entropy plus Gaussian-channel bits
    for each active latent's magnitude at precision SIGMA_Q."""
    bits = support_entropy_bits(f, eps=eps)
    for j in range(f.shape[1]):
        active = np.abs(f[:, j]) > eps
        p = float(active.mean())
        if p > 0:
            var = float(np.var(f[active, j]))
            bits += p * 0.5 * math.log2(1.0 + var / (SIGMA_Q**2))
    return float(bits)


def score(
    D: np.ndarray,
    f: np.ndarray,
    h: np.ndarray,
    h_hat: np.ndarray,
    W: np.ndarray,
    *,
    signed: bool = False,
    kl_bits: float | None = None,
    x: np.ndarray | None = None,
    n_parents: int | None = None,
) -> dict:
    """Reconstruction, sparsity, coding rate, ground-truth recovery and (when hierarchical)
    feature absorption of one dictionary."""
    represented = np.linalg.norm(W, axis=0) > 0.5  # only features the toy model kept
    active = np.abs(f) > 1e-3 if signed else f > 0
    alive = active.any(axis=0)
    out = {
        "explained_variance": explained_variance(h, h_hat),
        "l0": float(active.sum(1).mean()),  # active latents per input
        "dead_fraction": float((~alive).mean()),
        "coding_bits": float(kl_bits) if kl_bits is not None else mdl_bits(f),
        "mcc": mcc(D, W[:, represented]),  # mean max |cosine| to each true feature
        "per_feature": max_cosine(D, W[:, represented]).tolist(),  # the terms of that mean
    }
    if x is not None and n_parents is not None:
        out.update(feature_absorption(D, f, x, W, n_parents))
    return out


def fit(params: dict, acts: dict, training: dict) -> tuple[dict, dict, dict]:
    """Fit `n_runs` seeds on `acts["h"]`. Returns (bundle, history, per-seed + cross-seed)."""
    h_all = torch.as_tensor(acts["h"], dtype=torch.float32)
    x_all = acts.get("x")
    n_parents = acts.get("n_parents")
    n_test = len(h_all) // 5  # last 20% held out for the scores
    h, h_test = h_all[:-n_test], h_all[-n_test:]
    x_test = x_all[-n_test:] if x_all is not None else None
    d_in, kind = h.shape[1], params["kind"]
    if kind == "neurons":  # the network's own basis: nothing to train
        s = score(
            np.eye(d_in),
            h_test.numpy(),
            h_test.numpy(),
            h_test.numpy(),
            acts["W"],
            signed=True,
            x=x_test,
            n_parents=n_parents,
        )
        config = {"kind": kind, "d_in": d_in, "n_latents": d_in, "n_params": 0}
        return (
            {"kind": "sae", "weights": [], "config": config},
            {"runs": []},
            {"runs": [s], "cross_seed": {"seed_mcc": 1.0, "shared_fraction": 1.0}},
        )

    runs, weights, scores, dicts, alive_masks = [], [], [], [], []
    for r in range(training["n_runs"]):
        gen = seed_everything(params["seed"] + r)
        if kind == "beta_vae":
            mod: nn.Module = BetaVAE(d_in, params["n_latents"])
            beta = params.get("beta", 0.01)

            def loss_fn(m, hb, _beta=beta):
                h_hat, _, kl = m(hb)
                return ((hb - h_hat) ** 2).sum(1).mean() + _beta * kl.mean()

            after = None
        else:
            mod = SAE(
                d_in,
                params["n_latents"],
                kind,
                params.get("k"),
                theta_init=params.get("theta_init", 0.05),
                bandwidth=params.get("bandwidth", 0.05),
                groups=params.get("groups"),
            )
            after = mod.normalise

            if kind == "jumprelu":
                l0_coeff = params.get("l0_coeff", 0.003)

                def loss_fn(m, hb, _l0=l0_coeff):
                    pre = torch.relu(m.enc(hb - m.b_d))
                    theta = m.log_theta.exp()
                    f = _JumpReLUSTE.apply(pre, theta, m.bandwidth)
                    h_hat = m.decode(f)
                    l0 = _HeavisideSTE.apply(pre, theta, m.bandwidth).sum(1).mean()
                    return ((hb - h_hat) ** 2).sum(1).mean() + _l0 * l0
            elif kind == "matryoshka":

                def loss_fn(m, hb):
                    f = m.encode(hb)
                    losses = [((hb - m.decode(f, g)) ** 2).sum(1).mean() for g in m.groups]
                    return sum(losses) / len(losses)
            else:
                l1 = params.get("l1", 0.0)

                def loss_fn(m, hb, _l1=l1):
                    h_hat, f = m(hb)
                    return ((hb - h_hat) ** 2).sum(1).mean() + _l1 * f.sum(1).mean()

        runs.append(
            train(
                mod,
                lambda: h[torch.randint(len(h), (training["batch_size"],), generator=gen)],  # noqa: B023
                loss_fn,
                steps=training["steps"],
                lr=training["lr"],
                after_step=after,
            )
        )
        mod.eval()
        with torch.no_grad():
            if kind == "beta_vae":
                h_hat, f, kl = mod(h_test)
                kl_bits = float(kl.mean() / math.log(2.0))
                signed = True
            else:
                h_hat, f = mod(h_test)
                kl_bits = None
                signed = False
        D_np = mod.D.detach().numpy()
        f_np = f.numpy()
        alive = (np.abs(f_np) > 1e-3).any(0) if signed else (f_np > 0).any(0)
        dicts.append(D_np)
        alive_masks.append(alive)
        scores.append(
            score(
                D_np,
                f_np,
                h_test.numpy(),
                h_hat.numpy(),
                acts["W"],
                signed=signed,
                kl_bits=kl_bits,
                x=x_test,
                n_parents=n_parents,
            )
        )
        weights.append({k: v.detach().numpy().copy() for k, v in mod.state_dict().items()})

    s_mcc, s_shared = cross_seed_mcc(dicts, alive_masks)
    config = {**params, "d_in": d_in, "n_params": n_params(mod)}
    return (
        {"kind": "sae", "weights": weights, "config": config},
        {"runs": runs},
        {"runs": scores, "cross_seed": {"seed_mcc": s_mcc, "shared_fraction": s_shared}},
    )
