#!/usr/bin/env python3
"""Generate notebooks/ (never edit the .ipynb): one notebook per lesson that runs its
pipeline through `superposition.notebook` and discusses the results for newcomers.

    python3 scripts/make_notebooks.py

Each notebook: setup (clone and install when opened in the cloud), run the pipeline, the
leaderboard, the reconciliation to the paper, the findings, the figures, the audit trail, and
questions to take further. CI executes every notebook with `SUP_ENV=smoke`, so a notebook that
no longer matches its pipeline fails the build.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
REPO = "neeland/superposition"

SETUP = f"""# Setup: in Colab, Kaggle or SageMaker this clones and installs the repo; locally it is a no-op.
import os, subprocess, sys
if not os.path.exists("pyproject.toml") and not os.path.exists("../pyproject.toml"):
    subprocess.run(["git", "clone", "-q", "https://github.com/{REPO}.git"], check=True)
    os.chdir("superposition")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], check=True)
elif os.path.exists("../pyproject.toml"):
    os.chdir("..")
from superposition import __version__
from superposition.models.torch_utils import device
from superposition.notebook import audit, findings, leaderboard, reconciliation, run, show
print("superposition", __version__, "on", device())"""

# name -> (title, pipeline, intro, [(markdown, code), ...], questions)
NOTEBOOKS = {
    "00_quickstart": (
        "00 · Quickstart: the debate",
        None,
        "Runs every pipeline once, small and fast, and shows how a result is checked against a "
        "paper. Lesson: `lessons/00 Quickstart - The Debate.md`; report: `docs/index.html`.",
        [
            (
                "Run all five pipelines in smoke mode (a few hundred steps, two seeds).",
                'for p in ["toy", "sae", "probing", "absorption", "transformer"]:\n    run(p, env="smoke")',
            ),
            (
                "**Reconciliation.** Each benchmarked metric against the paper. In smoke mode the status "
                "is SKIPPED: a benchmark applies only to the reference setup (`kedro run`).",
                'reconciliation("toy")',
            ),
            (
                "**Audit trail.** Seconds and output sizes of every pipeline step.",
                "audit().head(12)",
            ),
        ],
        "Which claim in `docs/debate.yml` would you test first, and what result would count against it?",
    ),
    "01_toy_models": (
        "01 · Toy models of superposition",
        "toy",
        "Elhage et al. (2022): 20 features in 5 dimensions. With dense features the network keeps "
        "5; with sparse features it keeps more, in non-orthogonal directions.",
        [
            (
                "**W^T W** of the dense and the sparse model: a diagonal block against interference.",
                'show("toy", "dense")\nshow("toy", "sparse")',
            )
        ],
        "H3: what happens when the features are related (correlated groups)?",
    ),
    "02_sparse_autoencoders": (
        "02 · Sparse autoencoders",
        "sae",
        "Dictionaries of the sparse toy model's activations, scored against its true features: "
        "ReLU + L1, TopK, and the network's own neurons. Needs the `toy` pipeline's output.",
        [],
        "How do MCC and dead latents move with the number of latents, k and the L1 penalty?",
    ),
    "03_sparse_probing": (
        "03 · Sparse probing",
        "probing",
        "Dense probe against k-sparse probes on SAE latents and on neurons, in distribution and "
        "under covariate shift: the comparison of Kantamneni et al. (2025) and DeepMind (2025) "
        "on a model with known features. Needs the `toy` and `sae` outputs.",
        [],
        "H1: which gaps under shift are real? Do they survive a stronger shift (`probing.data.p_active_ood`)?",
    ),
    "04_transformer_mechanics": (
        "04 · Transformer mechanics",
        "transformer",
        "Nanda et al. (2023): a one-layer transformer learns modular addition, groks, and its "
        "neurons turn out to be single-frequency units. The same score is applied to SAE latents.",
        [
            (
                "**Grokking, the Fourier spectrum of the embedding, and clean units.**",
                'show("transformer", "grok")',
            )
        ],
        "H2: narrow the MLP (`squeeze_64`, `squeeze_16`). Coarser neurons, or mixtures?",
    ),
    "05_vaes_to_modern_saes": (
        "05 · From Disentangled VAEs to Modern SAEs",
        "absorption",
        "Bridges disentangled VAEs (Alemi et al. 2018; Locatello et al. 2019) to JumpReLU, "
        "BatchTopK and Matryoshka SAEs (Rajamanoharan 2024; Bussmann 2024, 2025): Rate-Distortion, "
        "cross-seed identifiability (Paulo & Belrose 2025) and feature absorption (Chanin 2024).",
        [
            (
                "**Rate-Distortion and cross-seed stability on the `sae` pipeline (H7, H9).**",
                'run("sae")\nleaderboard("sae")\nshow("sae")',
            ),
        ],
        "H7/H8/H9: Why does a Gaussian beta-VAE reconstruct superposed activations without "
        "identifying the true feature directions, and when does Matryoshka stop absorption?",
    ),
}
NEEDS = {
    "sae": ["toy"],
    "probing": ["toy", "sae"],
    "absorption": ["toy"],
}  # pipelines whose outputs a pipeline reads


def notebook(title, pipeline, intro, extra, question) -> nbf.NotebookNode:
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [md(f"# {title}\n\n{intro}"), code(SETUP)]
    if pipeline:
        runs = "\n".join(f'run("{p}")' for p in [*NEEDS.get(pipeline, []), pipeline])
        cells += [
            md("**Run the pipeline** (tracked in MLflow like `kedro run`)."),
            code(runs),
            md("**Leaderboard.** Mean and sd over seeds for each model."),
            code(f'leaderboard("{pipeline}")'),
            md("**Reconciliation to the paper** (PASS / FAIL at the reference setup)."),
            code(f'reconciliation("{pipeline}")'),
            md(
                "**Findings.** Which differences are real: paired gaps with 95% intervals, or the "
                "per-model verdicts."
            ),
            code(f'findings("{pipeline}")'),
            md("**Comparison figures.**"),
            code(f'show("{pipeline}")'),
        ]
    for text, src in extra:
        cells += [md(text), code(src)]
    cells.append(
        md(f"## Question to take further\n\n{question}\n\nAdd it with `/form-hypothesis`.")
    )
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
    }
    for i, c in enumerate(nb.cells):
        c["id"] = f"cell-{i}"  # stable ids: regenerating does not churn the diff
    return nb


def main() -> None:
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    for name, spec in NOTEBOOKS.items():
        nbf.write(notebook(*spec), out / f"{name}.ipynb")
    print(f"wrote {len(NOTEBOOKS)} notebooks to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
