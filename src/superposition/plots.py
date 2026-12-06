"""Diagnostic figures. Every function returns a matplotlib Figure (Kedro saves it,
kedro-mlflow logs it, the lessons embed it)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Figures have transparent backgrounds so they sit on any page (GitHub light/dark, wiki,
# Marp slides). Text, axes and grid use mid greys that stay readable on white and on near-black.
INK, MUTED, GRID = "#6e7781", "#8c959f", "#8c959f"
PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#db2777"]

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 110,
        "savefig.bbox": "tight",
        "savefig.transparent": True,
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.alpha": 0.35,
        "grid.linewidth": 0.8,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "font.size": 10,
        "legend.frameon": False,
    }
)


def named(figs: dict) -> dict:
    """Kedro's MatplotlibDataset writes dict keys as file names: add the extension."""
    return {k if k.endswith(".png") else f"{k}.png": v for k, v in figs.items()}


def _fig(w=6.4, h=4.0, ncols=1):
    return plt.subplots(1, ncols, figsize=(w, h), squeeze=False)


# --- Findings ---------------------------------------------------------------------------------


def gaps(table: pd.DataFrame, title: str) -> plt.Figure:
    """Forest plot of `findings.gaps` rows: each gap with its 95% interval. A gap is real when
    its interval clears 0 (blue), and not distinguishable from noise otherwise (grey)."""
    t = table.iloc[::-1]
    fig, ax = _fig(6.4, 0.42 * len(t) + 1.3)
    ax = ax[0, 0]
    y = np.arange(len(t))
    for yi, r in zip(y, t.itertuples()):
        colour = PALETTE[0] if r.verdict == "real" else MUTED
        ax.plot([r.ci_low, r.ci_high], [yi, yi], color=colour, lw=2.2, solid_capstyle="round")
        ax.plot(r.gap, yi, "o", color=colour, ms=6)
    ax.axvline(0, color=INK, lw=1)
    hi = np.sort(t.ci_high.to_numpy())
    if len(hi) > 2 and hi[-1] > 2 * hi[-2]:  # one huge gap would flatten the rest: clip it
        ax.set_xlim(right=1.25 * hi[-2])
        for yi, r in zip(y, t.itertuples()):
            if r.gap > 1.25 * hi[-2]:
                ax.annotate(f"{r.gap:.2f} →", (1, yi), xycoords=("axes fraction", "data"),
                            ha="right", va="center", color=PALETTE[0], fontsize=9)  # fmt: skip
    ax.set_yticks(y, [f"{r.worse} → {r.better}" for r in t.itertuples()])
    ax.set(xlabel="loss of the worse model minus the better one", title=title)
    return fig


def bars(values: dict[str, float], ylabel: str, title: str, errors: dict | None = None,
         line: float | None = None, line_label: str = "") -> plt.Figure:  # fmt: skip
    """One bar per model (with seed sd as error bars), and an optional reference line (a
    published value, or the number of hidden dimensions)."""
    fig, ax = _fig(max(4.5, 0.9 * len(values) + 2), 3.6)
    ax = ax[0, 0]
    ax.bar(list(values), list(values.values()), yerr=list((errors or {}).values()) or None,
           color=PALETTE[0], ecolor=MUTED, capsize=3)  # fmt: skip
    if line is not None:
        ax.axhline(line, color=PALETTE[1], ls="--", label=line_label)
        ax.legend()
    ax.set(ylabel=ylabel, title=title)
    ax.tick_params(axis="x", rotation=20)
    return fig


def curves(history: dict, keys: list[str], title: str, log: bool = True, step: int = 1):
    """Training curves of every seed (`history["runs"]`), one colour per key."""
    fig, ax = _fig()
    ax = ax[0, 0]
    for r, run in enumerate(history.get("runs", [])):
        for c, key in enumerate(keys):
            x = np.arange(len(run[key])) * step
            ax.plot(x, run[key], color=PALETTE[c], alpha=0.7, label=key if r == 0 else None)
    if log:
        ax.set_yscale("log")
    ax.set(xlabel="training step / epoch", title=title)
    ax.legend()
    return fig


# --- Toy models -------------------------------------------------------------------------------


def wtw(W: np.ndarray, b: np.ndarray, title: str) -> plt.Figure:
    """The paper's picture of a toy model: W^T W (features x features; off-diagonal =
    interference between features) next to the bias b."""
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 4.0), width_ratios=[10, 1])
    for ax, mat in zip(axes, (W.T @ W, b[:, None])):
        ax.imshow(mat, cmap="RdBu", vmin=-1, vmax=1)
        ax.set(xticks=[], yticks=[])
        ax.grid(False)
    axes[0].set_title(title)
    axes[1].set_title("b")
    return fig


def feature_geometry(geo: dict, title: str) -> plt.Figure:
    """Per feature: ||W_i|| (is it represented?), coloured by its interference with the
    other features (0 = orthogonal, >= 1 = fully shared direction)."""
    fig, ax = _fig()
    ax = ax[0, 0]
    colour = plt.cm.viridis(np.clip(geo["interference"], 0, 1))
    ax.bar(np.arange(len(geo["norm"])), geo["norm"], color=colour)
    ax.axhline(0.5, color=MUTED, ls="--", label="represented above this")
    ax.set(xlabel="feature (most important first)", ylabel="||W_i||", title=title)
    ax.legend()
    return fig


# --- Dictionaries -----------------------------------------------------------------------------


def recovery(per_feature: dict[str, list[float]], title: str) -> plt.Figure:
    """Ground truth made visible: for each true feature, the best cosine to a dictionary
    direction, one line per dictionary. 1 = the dictionary has that feature."""
    fig, ax = _fig()
    ax = ax[0, 0]
    for name, v in per_feature.items():
        ax.plot(v, marker="o", label=name)
    ax.set(xlabel="true feature (most important first)", ylabel="max |cosine|",
           ylim=(0, 1.05), title=title)  # fmt: skip
    ax.legend()
    return fig


def rate_distortion(points: dict[str, tuple[float, float]], title: str) -> plt.Figure:
    """Rate-Distortion plane (Alemi et al. 2018; Ayonrinde et al. 2024): X = coding rate
    (bits per input), Y = distortion (1 - explained variance). Lower-left is better."""
    fig, ax = _fig()
    ax = ax[0, 0]
    for i, (name, (rate, dist)) in enumerate(points.items()):
        c = PALETTE[i % len(PALETTE)]
        ax.scatter(rate, dist, s=75, color=c, zorder=3, label=name)
        ax.annotate(name, (rate, dist), xytext=(6, 4), textcoords="offset points",
                    fontsize=8.5, color=INK)  # fmt: skip
    ax.set(xlabel="rate (bits / input)", ylabel="distortion (1 - explained variance)", title=title)
    ax.set_ylim(bottom=-0.01)
    return fig


def grouped_bars(groups: dict[str, dict[str, float]], ylabel: str, title: str) -> plt.Figure:
    """Grouped bar chart: outer keys = x-axis models, inner keys = bar series."""
    models = list(groups)
    series = list(next(iter(groups.values())))
    fig, ax = _fig(max(5.2, 0.95 * len(models) + 1.8), 3.8)
    ax = ax[0, 0]
    x = np.arange(len(models))
    w = 0.8 / max(1, len(series))
    for i, s in enumerate(series):
        vals = [groups[m][s] for m in models]
        offset = (i - (len(series) - 1) / 2) * w
        ax.bar(x + offset, vals, w, label=s, color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(x, models, rotation=20)
    ax.set(ylabel=ylabel, ylim=(0, 1.05), title=title)
    ax.legend()
    return fig


# --- Probing ----------------------------------------------------------------------------------


def probing(rows: dict[str, pd.DataFrame], title: str) -> plt.Figure:
    """Mean AUROC of each probe over tasks, in distribution and under covariate shift."""
    fig, ax = _fig()
    ax = ax[0, 0]
    x = np.arange(len(rows))
    for i, (col, label) in enumerate([("auroc_test", "in distribution"), ("auroc_ood", "shifted")]):
        ax.bar(x + 0.4 * i - 0.2, [r[col].mean() for r in rows.values()], 0.4, label=label)
    ax.set_xticks(x, list(rows), rotation=20)
    ax.set(ylabel="AUROC (mean over tasks)", ylim=(0.5, 1.0), title=title)
    ax.legend()
    return fig


# --- Transformer ------------------------------------------------------------------------------


def spectrum(norms: np.ndarray, title: str) -> plt.Figure:
    """Norm of the embedding's Fourier component per frequency: a few tall bars = the
    network's key frequencies (Nanda et al. 2023, Figure 3)."""
    fig, ax = _fig()
    ax = ax[0, 0]
    ax.bar(np.arange(1, len(norms) + 1), norms, color=PALETTE[0])
    ax.set(xlabel="frequency k", ylabel="norm of Fourier component", title=title)
    return fig


def fve_hist(fve: dict[str, np.ndarray], threshold: float, title: str) -> plt.Figure:
    """How much of each unit's variance one frequency explains: network neurons next to the
    SAE latents of the same activations. Right of the dashed line = single-frequency."""
    fig, ax = _fig()
    ax = ax[0, 0]
    bins = np.linspace(0, 1, 26)
    for name, v in fve.items():
        ax.hist(v, bins=bins, alpha=0.6, density=True, label=f"{name} ({len(v)})")
    ax.axvline(threshold, color=MUTED, ls="--")
    ax.set(xlabel="variance explained by one frequency", ylabel="density", title=title)
    ax.legend()
    return fig
