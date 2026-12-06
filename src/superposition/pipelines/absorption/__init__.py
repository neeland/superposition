"""Feature absorption on hierarchical parent-child features (H8): Chanin et al. (2024),
"A is for Absorption" (arXiv:2409.14507) and Bussmann et al. (2025), "Learning Multi-Level
Features with Matryoshka Sparse Autoencoders" (arXiv:2503.17547).

kedro run --pipeline absorption     # needs `hierarchical.toy_model` (kedro run --pipeline toy)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from kedro.pipeline import Pipeline, node, pipeline

from superposition import findings, plots
from superposition.models import sae
from superposition.pipelines.common import model_pipeline, seed_metrics

MODELS = [
    "abs_neurons",
    "abs_beta_vae",
    "abs_relu",
    "abs_topk",
    "abs_batch_topk",
    "abs_jumprelu",
    "abs_matryoshka",
]
SOURCE = "hierarchical"  # the hierarchical toy model whose activations are decomposed
SCORES = [
    "mcc",
    "parent_mcc",
    "child_mcc",
    "absorption_rate",
    "explained_variance",
    "l0",
    "dead_fraction",
    "coding_bits",
]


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
    figs = {
        "recovery": plots.recovery(
            {"seed 0": scores["runs"][0]["per_feature"]}, "Hierarchical features recovered"
        )
    }
    if history["runs"]:
        figs["training"] = plots.curves(history, ["loss"], "Dictionary loss", step=100)
    return plots.named(figs)


def compare(*args):
    """Leaderboard, paired gaps over hierarchical features (1 - max cosine), and absorption."""
    k = len(MODELS)
    metrics, scores = args[:k], args[k:]
    table = pd.DataFrame([{"model": n, **m} for n, m in zip(MODELS, metrics)])
    per_feature = {n: s["runs"][0]["per_feature"] for n, s in zip(MODELS, scores)}
    found = findings.gaps({n: 1 - np.asarray(v) for n, v in per_feature.items()})
    hier = {
        n.removeprefix("abs_"): {
            "parent MCC": float(m["parent_mcc"]),
            "child MCC": float(m["child_mcc"]),
            "absorption rate": float(m["absorption_rate"]),
        }
        for n, m in zip(MODELS, metrics)
    }
    figs = {
        "absorption": plots.grouped_bars(
            hier, "score (lower absorption is better)", "Parent recovery vs feature absorption (H8)"
        ),
        "gaps": plots.gaps(found, "Gaps in hierarchical feature recovery (1 - max cosine)"),
    }
    return table, found, plots.named(figs)


def create_pipeline(**kwargs) -> Pipeline:
    prep = node(
        activations,
        [f"{SOURCE}.toy_model", "params:absorption.data"],
        "abs_acts",
        name="sample_hierarchical_activations",
    )
    models = sum(
        (
            model_pipeline(
                "absorption",
                "abs",
                m,
                fit=(
                    sae.fit,
                    ["params:model", "abs_acts", "params:absorption.training"],
                    ["abs_model", "abs_history", "abs_scores"],
                ),
                evaluate=(evaluate, ["abs_scores", "abs_model"]),
                figures=(figures, ["abs_scores", "abs_history"]),
                shared={"abs_acts", "params:absorption.training"},
            )
            for m in MODELS
        ),
        Pipeline([]),
    )
    comp = node(
        compare,
        [f"{m}.abs_metrics" for m in MODELS] + [f"{m}.abs_scores" for m in MODELS],
        ["abs_leaderboard", "abs_findings", "abs_comparison_figures"],
        name="compare_absorption",
    )
    return pipeline(pipeline([prep]) + models + pipeline([comp]), tags="absorption")
