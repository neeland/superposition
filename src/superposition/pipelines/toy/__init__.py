"""Toy models of superposition (Elhage et al. 2022): when does a network store more features
than it has dimensions?

kedro run --pipeline toy
kedro run --pipeline toy --namespaces dense,sparse
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from kedro.pipeline import Pipeline, node, pipeline

from superposition import plots
from superposition.models import toy
from superposition.pipelines.common import model_pipeline, seed_metrics

MODELS = ["linear", "dense", "sparse", "very_sparse", "correlated", "hierarchical"]


def evaluate(bundle: dict, analysis: dict) -> dict:
    """Per seed: features represented (||W_i|| above the threshold), dimensions per feature
    D* = m / ||W||_F^2, largest interference, and within/across-group interference (H3); then
    mean and sd over seeds."""
    c = bundle["config"]
    gids = toy.group_ids(c["n_features"], c.get("structure", "independent"), c.get("n_groups", 10))
    geos = [
        toy.geometry(w["W"], analysis["represented_norm"], groups=gids) for w in bundle["weights"]
    ]
    per_seed = [
        {
            "n_represented": g["n_represented"],
            "dims_per_feature": g["dims_per_feature"],
            "max_interference": float(g["interference"].max()),
            "within_interference": g["within_interference"],
            "across_interference": g["across_interference"],
        }
        for g in geos
    ]
    keys = [
        "n_represented",
        "dims_per_feature",
        "max_interference",
        "within_interference",
        "across_interference",
    ]
    m = seed_metrics(per_seed, keys)
    return {**m, "n_hidden": c["n_hidden"], "n_params": c["n_params"]}


def figures(bundle: dict, history: dict, analysis: dict) -> dict:
    c = bundle["config"]
    w = bundle["weights"][0]
    struct = c.get("structure", "independent")
    label = f"1 - S = {c['p_active']}" + (f", {struct}" if struct != "independent" else "")
    gids = toy.group_ids(c["n_features"], struct, c.get("n_groups", 10))
    geo = toy.geometry(w["W"], analysis["represented_norm"], groups=gids)
    return plots.named(
        {
            "wtw": plots.wtw(w["W"], w["b"], f"W^T W ({label})"),
            "geometry": plots.feature_geometry(geo, f"Feature norms and interference ({label})"),
            "training": plots.curves(history, ["loss"], "Importance-weighted MSE", step=100),
        }
    )


def compare(*metrics: dict):
    """Leaderboard, and the finding: which models hold more features than dimensions."""
    table = pd.DataFrame([{"model": n, **m} for n, m in zip(MODELS, metrics)])
    cols = [
        "model",
        "n_represented",
        "n_represented_sd",
        "n_hidden",
        "within_interference",
        "across_interference",
    ]
    found = table[cols].copy()
    found["extra_features"] = found.n_represented - found.n_hidden
    found["verdict"] = np.where(found.extra_features > 0, "superposition", "no superposition")
    fig = plots.bars(
        dict(zip(table.model, table.n_represented)),
        "features represented",
        "Features represented vs hidden dimensions",
        errors=dict(zip(table.model, table.n_represented_sd)),
        line=float(table.n_hidden.iloc[0]),
        line_label="hidden dimensions m (base)",
    )
    return table, found, plots.named({"represented": fig})


def create_pipeline(**kwargs) -> Pipeline:
    shared = {"params:toy.data", "params:toy.training", "params:toy.analysis"}
    models = sum(
        (
            model_pipeline(
                "toy",
                "toy",
                m,
                fit=(
                    toy.fit,
                    ["params:model", "params:toy.data", "params:toy.training"],
                    ["toy_model", "toy_history"],
                ),
                evaluate=(evaluate, ["toy_model", "params:toy.analysis"]),
                figures=(figures, ["toy_model", "toy_history", "params:toy.analysis"]),
                shared=shared,
            )  # fmt: skip
            for m in MODELS
        ),
        Pipeline([]),
    )
    comp = node(
        compare,
        [f"{m}.toy_metrics" for m in MODELS],
        ["toy_leaderboard", "toy_findings", "toy_comparison_figures"],
        name="compare_toy_models",
    )
    return pipeline(models + pipeline([comp]), tags="toy")
