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
IN_COLAB = "google.colab" in sys.modules
if not os.path.exists("pyproject.toml") and not os.path.exists("../pyproject.toml"):
    subprocess.run(["git", "clone", "-q", "https://github.com/{REPO}.git"], check=True)
    os.chdir("superposition")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], check=True)
elif os.path.exists("../pyproject.toml"):
    os.chdir("..")
if IN_COLAB:
    try:
        from google.colab import userdata
        tok = userdata.get("HF_TOKEN")
        if tok:
            os.environ["HF_TOKEN"] = tok
    except Exception:
        pass
from superposition import __version__
from superposition.models.torch_utils import device
from superposition.notebook import audit, findings, leaderboard, reconciliation, run, show
print("superposition", __version__, "on", device(), "| colab:", IN_COLAB)"""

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
    "06_colab_hf_learning_path": (
        "06 · Interactive HF + Colab Learning Path: Superposition → SAEs → Real LLMs → Circuits",
        None,
        "A 6-stage, code-centric mechanistic interpretability lab connected to Hugging Face Hub "
        "and Google Colab GPU. Edit the hyperparameters in each stage, compare toy ground-truth "
        "recovery against real-LLM SAEBench / OpenAI TopK probing, and jump out to ARENA 3.0, "
        "SAELens, `dictionary_learning`, `EleutherAI/sparsify`, NNsight, Neuronpedia, and "
        "`circuit-tracer`.",
        [
            (
                "### Stage 1 · Reproduce Superposition (ARENA 3.0 + Elhage et al. 2022)\n\n"
                "Sweep feature sparsity `p_active` from dense (`1.0`) to very sparse (`0.05`) in "
                "5 dimensions with 20 features and inspect how `n_represented` and $W^T W$ "
                "interference shift. Try changing `n_features`, `n_hidden`, or `importance_decay`.",
                """import pandas as pd
from superposition.models import toy

data_cfg = {"n_features": 20, "n_hidden": 5, "importance_decay": 0.7}
train_cfg = {"steps": 600, "batch_size": 256, "lr": 1e-2, "n_runs": 1}
rows = []
for p_active in [1.0, 0.3, 0.1, 0.05]:
    bundle, hist = toy.fit({"p_active": p_active, "relu": True, "seed": 0}, data_cfg, train_cfg)
    g = toy.geometry(bundle["weights"][0]["W"])
    rows.append({
        "p_active": p_active,
        "n_represented": g["n_represented"],
        "dims_per_feature": g["dims_per_feature"],
        "final_loss": hist["runs"][0]["loss"][-1],
    })
pd.DataFrame(rows).round(4)""",
            ),
            (
                "### Stage 2 · Recover Known Features (ARENA SAE + SAELens SynthSAEBench)\n\n"
                "Train a Gaussian β-VAE, ReLU+L1 SAE, TopK SAE, and BatchTopK SAE on the *exact* "
                "same superposed toy activations and score them against ground-truth directions "
                "(MCC), Rate-Distortion (`coding_bits`), and reconstruction (`explained_variance`).",
                """import torch
from superposition.models import sae

bundle, _ = toy.fit(
    {"p_active": 0.1, "relu": True, "seed": 0},
    {"n_features": 20, "n_hidden": 5, "importance_decay": 0.7},
    {"steps": 800, "batch_size": 256, "lr": 1e-2, "n_runs": 1},
)
W = bundle["weights"][0]["W"]
x = toy.sample(4096, 20, 0.1, torch.Generator().manual_seed(0)).numpy()
acts = {"h": (x @ W.T).astype("float32"), "W": W.astype("float32")}
train_cfg = {"steps": 400, "batch_size": 256, "lr": 3e-3, "n_runs": 1}
specs = [
    ("beta_vae", {"kind": "beta_vae", "n_latents": 16, "beta": 0.05, "seed": 0}),
    ("relu_l1", {"kind": "relu", "n_latents": 32, "l1": 0.05, "seed": 0}),
    ("topk", {"kind": "topk", "n_latents": 32, "k": 3, "seed": 0}),
    ("batch_topk", {"kind": "batch_topk", "n_latents": 32, "k": 3, "seed": 0}),
]
out = []
for name, spec in specs:
    _, _, sc = sae.fit(spec, acts, train_cfg)
    r = sc["runs"][0]
    out.append({
        "model": name,
        "ev": r["explained_variance"],
        "l0": r["l0"],
        "coding_bits": r["coding_bits"],
        "mcc": r["mcc"],
    })
pd.DataFrame(out).round(4)""",
            ),
            (
                "### Stage 3 · Modify the Encoder (`dictionary_learning` + Feature Absorption, H8)\n\n"
                "Run the `absorption` pipeline in smoke mode (or `env='local'` on Colab) to "
                "compare fixed `TopK`, `JumpReLU`, `BatchTopK`, and nested `Matryoshka` SAEs on "
                "hierarchical parent→child features (Chanin et al. 2024; Bussmann et al. 2025).",
                """run("toy", env="smoke")
run("absorption", env="smoke")
leaderboard("absorption")""",
            ),
            (
                "### Stage 4 · Real LLM Activations & Public HF SAEs on Colab GPU\n\n"
                "Inspect frozen real-LLM Stage-1 results from Hugging Face Hub models "
                "(`EleutherAI/pythia-160m-deduped` across 6 matched-L0 SAEBench architectures and "
                "`openai-community/gpt2` with OpenAI TopK 32k/128k). Set `RUN_LIVE_COLAB_LM = True` "
                "on a Colab GPU to run `scripts/run_stage1_lm.py` live against Hugging Face Hub.",
                """import json
from pathlib import Path

for d in sorted(Path("reference").glob("stage1_*")):
    meta = json.loads((d / "stage1_meta.json").read_text())
    print(f"=== {d.name}: {meta['model']} L{meta['layer']} ({meta.get('n_tasks', 5)} tasks) ===")
    print(pd.DataFrame(meta["dictionaries"]).T.round(4))
    print()

RUN_LIVE_COLAB_LM = False  # flip to True on Colab GPU (requires `pip install -e ".[lm]" datasets`)
if RUN_LIVE_COLAB_LM:
    subprocess.run(
        [
            sys.executable, "scripts/run_stage1_lm.py",
            "--model", "EleutherAI/pythia-160m-deduped",
            "--layer", "8", "--suite", "full", "--n-samples", "512", "--ks", "1,16",
            "--sae", "saebench_topk=hf://adamkarvonen/saebench_pythia-160m-deduped_width-2pow14_date-0108::TopK_pythia-160m-deduped__0108/resid_post_layer_8/trainer_2",
            "--sae", "saebench_matryoshka=hf://adamkarvonen/saebench_pythia-160m-deduped_width-2pow14_date-0108::MatryoshkaBatchTopK_pythia-160m-deduped__0108/resid_post_layer_8/trainer_2",
        ],
        check=True,
    )""",
            ),
            (
                "### Stage 5 · Evaluate Rigorously (Holm-Adjusted Paired Intervals & Effect Sizes)\n\n"
                "Never rank probing methods on point averages alone. Compute paired 95% confidence "
                "intervals, Holm-adjusted p-values, and task win-rates over the frozen real-LLM "
                "runs using `superposition.findings`.",
                """from pathlib import Path
from superposition import findings as sup_findings

stage1_dirs = sorted(Path("reference").glob("stage1_*"))
target = next((d for d in stage1_dirs if d.name == "stage1_pythia160m"), stage1_dirs[-1])
rows_df = pd.read_csv(target / "stage1_rows.csv")
primary_k = int(rows_df["k"].max()) if "k" in rows_df.columns else None
if primary_k is not None:
    rows_df = rows_df[(rows_df["k"] == 0) | (rows_df["k"] == primary_k)]
losses = {
    m: 1.0 - g.sort_values("task")["auroc_ood"].to_numpy()
    for m, g in rows_df.groupby("method")
}
sup_findings.gaps(losses).sort_values("p_holm").head(12).round(4)""",
            ),
            (
                "### Stage 6 · Next Steps: Circuits, Transcoders & Ecosystem Map\n\n"
                "- **Interactive feature explorer:** [Neuronpedia](https://www.neuronpedia.org/) (`GPT-2`, `Pythia`, `Gemma Scope`)\n"
                "- **Curriculum:** [ARENA 3.0](https://github.com/callummcdougall/ARENA_3.0) (toy superposition → SAEs → SAE circuits)\n"
                "- **Libraries:** [SAELens](https://github.com/jbloomAus/SAELens) ([docs](https://decoderesearch.github.io/SAELens/)), "
                "[dictionary_learning](https://github.com/saprmarks/dictionary_learning), "
                "[EleutherAI/sparsify](https://github.com/EleutherAI/sparsify), "
                "[NNsight tutorials](https://nnsight.net/tutorials/), "
                "[SAEBench](https://github.com/adamkarvonen/SAEBench), "
                "[circuit-tracer](https://github.com/safety-research/circuit-tracer)\n"
                "- **Versioning warning:** Current SAELens installs TransformerLens 4 (which removed "
                "`HookedTransformer` in favour of `SAETransformerBridge`); pin separate environments "
                "for older course notebooks vs current-library experiments.",
                'print("Ready for Stage 6: try `circuit-tracer` demos/circuit_tracing_tutorial.ipynb or NNsight tutorials!")',
            ),
        ],
        "Build a synthetic feature generator with adjustable sparsity and correlations, compare "
        "SAE architectures on ground-truth MCC and absorption, then test the winner on "
        "`EleutherAI/pythia-160m-deduped` via `scripts/colab_run.sh`.",
    ),
}
NEEDS = {
    "sae": ["toy"],
    "probing": ["toy", "sae"],
    "absorption": ["toy"],
}  # pipelines whose outputs a pipeline reads


def notebook(name, title, pipeline, intro, extra, question) -> nbf.NotebookNode:
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    colab_url = f"https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{name}.ipynb"
    badge = f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url})"
    cells = [md(f"# {title}\n\n{badge}\n\n{intro}"), code(SETUP)]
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
        nbf.write(notebook(name, *spec), out / f"{name}.ipynb")
    print(f"wrote {len(NOTEBOOKS)} notebooks to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
