"""Dictionaries of a superposed toy model's activations, scored against its true features:
SAEs (ReLU, TopK) against the network's own basis (`neurons`).

kedro run --pipeline sae            # needs `sparse.toy_model` (kedro run --pipeline toy)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from kedro.pipeline import Pipeline, node, pipeline

from superposition import findings, plots
from superposition.models import sae
from superposition.pipelines.common import model_pipeline, seed_metrics

MODELS = ["neurons", "beta_vae", "relu", "topk", "batch_topk", "jumprelu", "matryoshka"]
SOURCE = "sparse"  # the toy model whose activations are decomposed (a `toy` namespace)
SCORES = ["mcc", "explained_variance", "l0", "dead_fraction", "coding_bits"]


def activations(toy_bundle: dict, data: dict) -> dict:
    return sae.activations(toy_bundle, data["p_active"], data["n_samples"], data["seed"])


def evaluate(scores: dict, bundle: dict) -> dict:
    cross = scores.get("cross_seed", {})
    return {
        **seed_metrics(scores["runs"], SCORES),
        "seed_mcc": float(cross.get("seed_mcc", 1.0)),
        "shared_fraction": float(cross.get("shared_fraction", 1.0)),
        "n_params": bundle["config"]["n_params"],
    }


def figures(scores: dict, history: dict) -> dict:
    figs = {"recovery": plots.recovery({"seed 0": scores["runs"][0]["per_feature"]},
                                       "True features recovered")}  # fmt: skip
    if history["runs"]:
        figs["training"] = plots.curves(history, ["loss"], "Dictionary loss", step=100)
    return plots.named(figs)


def compare(*args):
    """Leaderboard, paired gaps (loss = 1 - max cosine per true feature), and Rate-Distortion."""
    k = len(MODELS)
    metrics, scores = args[:k], args[k:]
    table = pd.DataFrame([{"model": n, **m} for n, m in zip(MODELS, metrics)])
    per_feature = {n: s["runs"][0]["per_feature"] for n, s in zip(MODELS, scores)}
    found = findings.gaps({n: 1 - np.asarray(v) for n, v in per_feature.items()})
    rd = {
        n: (float(m["coding_bits"]), float(1.0 - m["explained_variance"]))
        for n, m in zip(MODELS, metrics)
    }
    figs = {
        "recovery": plots.recovery(per_feature, "True features recovered, by dictionary"),
        "gaps": plots.gaps(found, "Gaps in feature recovery (1 - max cosine)"),
        "rate_distortion": plots.rate_distortion(
            rd, "Rate-Distortion frontier (bits vs 1 - explained variance)"
        ),
        "seed_stability": plots.bars(
            dict(zip(table.model, table.shared_fraction)),
            "shared alive features (|cos| >= 0.9)",
            "Cross-seed dictionary stability (Paulo & Belrose 2025)",
        ),
    }
    return table, found, plots.named(figs)


def create_pipeline(**kwargs) -> Pipeline:
    prep = node(activations, [f"{SOURCE}.toy_model", "params:sae.data"], "sae_acts",
                name="sample_activations")  # fmt: skip
    models = sum(
        (
            model_pipeline(
                "sae",
                "sae",
                m,
                fit=(
                    sae.fit,
                    ["params:model", "sae_acts", "params:sae.training"],
                    ["sae_model", "sae_history", "sae_scores"],
                ),
                evaluate=(evaluate, ["sae_scores", "sae_model"]),
                figures=(figures, ["sae_scores", "sae_history"]),
                shared={"sae_acts", "params:sae.training"},
            )  # fmt: skip
            for m in MODELS
        ),
        Pipeline([]),
    )
    comp = node(
        compare,
        [f"{m}.sae_metrics" for m in MODELS] + [f"{m}.sae_scores" for m in MODELS],
        ["sae_leaderboard", "sae_findings", "sae_comparison_figures"],
        name="compare_dictionaries",
    )
    return pipeline(pipeline([prep]) + models + pipeline([comp]), tags="sae")
