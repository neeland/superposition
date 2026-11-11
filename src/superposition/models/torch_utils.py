"""Shared PyTorch helpers: seeding, device choice, parameter counts, an Adam loop."""

from __future__ import annotations

import os
import random
from collections.abc import Callable

import numpy as np
import torch
from torch import nn


def seed_everything(seed: int) -> torch.Generator:
    """Seed Python, NumPy and PyTorch; returns a CPU generator for sampling data."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def device(small: bool = False) -> torch.device:
    """Training device: `SUP_DEVICE` if set (cpu, cuda, mps); else CUDA, else Apple MPS, else
    the CPU. `small=True` (the toy models and SAEs: a few hundred weights, where launching a
    GPU kernel costs more than the arithmetic) stays on the CPU unless `SUP_DEVICE` says
    otherwise. Everything is float32, which MPS requires. Models return to the CPU after
    training, so scoring and figures are device-independent."""
    name = os.environ.get("SUP_DEVICE")
    if not name:
        mps = torch.backends.mps.is_available()
        name = "cpu" if small else "cuda" if torch.cuda.is_available() else "mps" if mps else "cpu"
    return torch.device(name)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train(
    model: nn.Module,
    batch: Callable[[], torch.Tensor],
    loss_fn: Callable[[nn.Module, torch.Tensor], torch.Tensor],
    *,
    steps: int,
    lr: float,
    after_step: Callable[[], None] | None = None,
    log_every: int = 100,
) -> dict:
    """Minimise `loss_fn(model, batch())` with Adam for `steps` steps on fresh batches.
    `after_step` runs after each update (e.g. renormalise a decoder). Returns the loss every
    `log_every` steps as `{"loss": [...]}`: the shape `training_log.curves` reads."""
    dev = device(small=True)
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"loss": []}
    for step in range(steps):
        loss = loss_fn(model, batch().to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if after_step:
            after_step()
        if step % log_every == 0 or step == steps - 1:
            history["loss"].append(float(loss.detach()))
    model.cpu()
    return history
