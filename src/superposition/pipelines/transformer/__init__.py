"""A vanilla transformer with a known mechanism (modular addition, Nanda et al. 2023): train
it, read off its Fourier features, and ask whether its neurons or an SAE's latents are the
cleaner units.

kedro run --pipeline transformer
kedro run --pipeline transformer --namespaces grok
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from kedro.pipeline import Pipeline, node, pipeline

from superposition import plots
from superposition.models import sae
from superposition.models import transformer as tx
from superposition.pipelines.common import model_pipeline, seed_metrics

MODELS = ["grok", "no_decay", "squeeze_64", "squeeze_16"]


def mechanics(bundle: dict, analysis: dict) -> dict:
    """Per seed: each neuron's single-frequency variance explained and its frequency, the
    embedding's Fourier spectrum, and the same score for the latents of a TopK SAE trained
    on the same neuron activations (reusing `models/sae.py`)."""
    p, runs = bundle["config"]["p"], []
    for r in range(len(bundle["weights"])):
        acts = tx.neuron_activations(bundle, r)
        fve, freq = tx.single_frequency_fve(acts, p)
        d = analysis["dictionary"]
        dictionary, _, scores = sae.fit(
            {"kind": "topk", "seed": r, **d["model"]},
            {"h": acts / acts.std(), "W": np.eye(acts.shape[1])},  # no ground-truth directions here
            {**d["training"], "n_runs": 1},
        )
        with torch.no_grad():
            latents = sae._load(dictionary, 0).encode(torch.as_tensor(acts / acts.std())).numpy()
        live = latents.max(0) > 0
        runs.append(
            {
                "neuron_fve": fve,
                "neuron_freq": freq,
                "spectrum": tx.embedding_spectrum(bundle["weights"][r]["embed.weight"], p),
                "latent_fve": tx.single_frequency_fve(latents[:, live], p)[0],
                "sae_explained_variance": scores["runs"][0]["explained_variance"],
            }
        )
    return {"runs": runs}


def evaluate(history: dict, mech: dict, bundle: dict, analysis: dict) -> dict:
    thr, every = analysis["fve_threshold"], bundle["config"]["log_every"]
    per_seed = []
    for h, m in zip(history["runs"], mech["runs"]):
        clean = m["neuron_fve"] > thr
        acc = np.asarray(h["test_accuracy"])
        counts = np.bincount(m["neuron_freq"][clean])
        per_seed.append(
            {
                "test_accuracy": float(acc[-1]),
                "test_loss": h["test_loss"][-1],
                "train_loss": h["loss"][-1],
                # first logged epoch with test accuracy above 99% (-1: never grokked)
                "grok_epoch": int(np.argmax(acc > 0.99)) * every if (acc > 0.99).any() else -1,
                "clean_neuron_share": float(clean.mean()),
                # frequencies that at least 2% of the clean neurons use
                "n_frequencies": int((counts >= max(1, 0.02 * clean.sum())).sum()),
                "clean_latent_share": (
                    float((m["latent_fve"] > thr).mean()) if len(m["latent_fve"]) else 0.0
                ),
                "sae_explained_variance": m["sae_explained_variance"],
            }
        )
    m = seed_metrics(per_seed, list(per_seed[0]))
    return {**m, "n_params": bundle["config"]["n_params"]}


def figures(history: dict, mech: dict, bundle: dict, analysis: dict) -> dict:
    m, every = mech["runs"][0], bundle["config"]["log_every"]
    return plots.named(
        {
            "grokking": plots.curves(
                history, ["loss", "test_loss"], "Train vs test loss", step=every
            ),  # fmt: skip
            "accuracy": plots.curves(
                history, ["test_accuracy"], "Test accuracy", log=False, step=every
            ),  # fmt: skip
            "spectrum": plots.spectrum(m["spectrum"], "Embedding W_E in the Fourier basis"),
            "units": plots.fve_hist(
                {"neurons": m["neuron_fve"], "SAE latents": m["latent_fve"]},
                analysis["fve_threshold"],
                "Are the units single-frequency?",
            ),
        }  # fmt: skip
    )


def compare(*metrics: dict):
    """Leaderboard, and the finding: per model, the share of clean neurons vs clean latents."""
    table = pd.DataFrame([{"model": n, **m} for n, m in zip(MODELS, metrics)])
    cols = ["model", "test_accuracy", "clean_neuron_share", "clean_neuron_share_sd",
            "clean_latent_share", "clean_latent_share_sd", "n_runs"]  # fmt: skip
    found = table[cols].copy()
    found["cleaner_unit"] = np.where(found.clean_neuron_share >= found.clean_latent_share,
                                     "neurons", "SAE latents")  # fmt: skip
    fig = plots.bars(dict(zip(table.model, table.clean_neuron_share)),
                     "share of single-frequency neurons", "Clean neurons by model",
                     errors=dict(zip(table.model, table.clean_neuron_share_sd)))  # fmt: skip
    return table, found, plots.named({"clean_neurons": fig})


def create_pipeline(**kwargs) -> Pipeline:
    shared = {"params:transformer.data", "params:transformer.training",
              "params:transformer.analysis"}  # fmt: skip
    mech = node(mechanics, ["tx_model", "params:transformer.analysis"], "tx_mechanics",
                name="mechanics")  # fmt: skip
    models = Pipeline([])
    for m in MODELS:
        base = model_pipeline(
            "transformer", "tx", m,
            fit=(tx.fit, ["params:model", "params:transformer.data", "params:transformer.training"],
                 ["tx_model", "tx_history"]),
            evaluate=(evaluate, ["tx_history", "tx_mechanics", "tx_model",
                                 "params:transformer.analysis"]),
            figures=(figures, ["tx_history", "tx_mechanics", "tx_model",
                               "params:transformer.analysis"]),
            shared=shared,
        )  # fmt: skip
        analysis = "params:transformer.analysis"
        extra = pipeline([mech], namespace=m, parameters={analysis: analysis})
        models += base + extra
    comp = node(
        compare,
        [f"{m}.tx_metrics" for m in MODELS],
        ["tx_leaderboard", "tx_findings", "tx_comparison_figures"],
        name="compare_transformers",
    )
    return pipeline(models + pipeline([comp]), tags="transformer")
