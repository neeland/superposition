"""Downstream use: detect a concept from activations, in distribution and under covariate
shift. Dense probe vs k-sparse probes on SAE latents and on neurons: the comparison of
Kantamneni et al. (2025) and the DeepMind negative-results post, on a model with known features.

kedro run --pipeline probing        # needs the `toy` and `sae` pipelines' outputs
"""

from __future__ import annotations

import pandas as pd
from kedro.pipeline import Pipeline, node, pipeline

from superposition import findings, plots
from superposition.models import probes, sae
from superposition.pipelines.common import model_pipeline, seed_metrics
from superposition.pipelines.sae import SOURCE

# probe namespace -> the dictionary (an `sae` namespace) whose latents it reads
MODELS = {
    "dense_probe": "neurons",
    "neuron_k1": "neurons",
    "neuron_poles_k1": "neurons",
    "beta_vae_k1": "beta_vae",
    "sae_k1": "topk",
    "sae_k5": "topk",
    "batch_topk_k1": "batch_topk",
    "jumprelu_k1": "jumprelu",
    "matryoshka_k1": "matryoshka",
}


def probe_sets(toy_bundle: dict, data: dict) -> dict:
    """Inputs x (the labels: is feature j active?) and activations h for three splits. `ood`
    is sampled with denser features than training: more features collide per input."""
    splits = {"train": (data["p_active"], 0), "test": (data["p_active"], 1),
              "ood": (data["p_active_ood"], 2)}  # fmt: skip
    return {
        s: sae.activations(toy_bundle, p, data["n_samples"], data["seed"] + i)
        for s, (p, i) in splits.items()
    }


def fit(params: dict, sets: dict, dictionary: dict, data: dict) -> pd.DataFrame:
    latents = {s: sae.encode(dictionary, d["h"]) for s, d in sets.items()}
    labels = {s: d["x"] for s, d in sets.items()}
    return pd.DataFrame(probes.run(params, latents, labels, list(range(data["n_tasks"]))))


def evaluate(rows: pd.DataFrame) -> dict:
    m = seed_metrics(rows.to_dict("records"), ["auroc_test", "auroc_ood"])  # sd over tasks
    return {**m, "n_tasks": m.pop("n_runs")}


def figures(rows: pd.DataFrame) -> dict:
    return plots.named({"tasks": plots.probing({"this probe": rows}, "AUROC over tasks")})


def compare(*args):
    """Leaderboard and paired gaps over tasks: loss = 1 - AUROC under shift."""
    k = len(MODELS)
    metrics, rows = args[:k], dict(zip(MODELS, args[k:]))
    table = pd.DataFrame([{"model": n, **m} for n, m in zip(MODELS, metrics)])
    found = findings.gaps({n: 1 - r.auroc_ood.to_numpy() for n, r in rows.items()})
    figs = {
        "auroc": plots.probing(rows, "Probes: in distribution vs shifted"),
        "gaps": plots.gaps(found, "Gaps in shifted AUROC (1 - AUROC)"),
    }
    return table, found, plots.named(figs)


def create_pipeline(**kwargs) -> Pipeline:
    prep = node(probe_sets, [f"{SOURCE}.toy_model", "params:probing.data"], "probe_sets",
                name="sample_probe_sets")  # fmt: skip
    models = sum(
        (
            model_pipeline(
                "probing",
                "probe",
                m,
                fit=(
                    fit,
                    ["params:model", "probe_sets", f"{d}.sae_model", "params:probing.data"],
                    "probe_rows",
                ),
                evaluate=(evaluate, ["probe_rows"]),
                figures=(figures, ["probe_rows"]),
                shared={"probe_sets", f"{d}.sae_model", "params:probing.data"},
            )  # fmt: skip
            for m, d in MODELS.items()
        ),
        Pipeline([]),
    )
    comp = node(
        compare,
        [f"{m}.probe_metrics" for m in MODELS] + [f"{m}.probe_rows" for m in MODELS],
        ["probe_leaderboard", "probe_findings", "probe_comparison_figures"],
        name="compare_probes",
    )
    return pipeline(pipeline([prep]) + models + pipeline([comp]), tags="probing")
