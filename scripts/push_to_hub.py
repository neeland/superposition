#!/usr/bin/env python3
"""Publish the frozen reference run to the Hugging Face Hub: models, datasets, Space, and an
optional community Collection linking our artifacts with the shared Hub models/datasets we build on.

    python3 scripts/push_to_hub.py                 # dry run: lists what would be uploaded
    python3 scripts/push_to_hub.py --push          # upload (private repos)
    python3 scripts/push_to_hub.py --push --public # upload and make the repos public

What goes where (namespace = HF_NAMESPACE, else the token's user):

  model    <ns>/superposition-<pipeline>-<model>   one `seed_<r>.safetensors` per seed,
                                                   `config.json`, and a model card with arXiv
                                                   tags (linking onto hf.co/papers), metrics,
                                                   and PASS/FAIL reconciliation
  dataset  <ns>/superposition-results              reference/: metrics, reconciliation,
                                                   findings, stage1_pythia70m, environment —
                                                   tagged with every cited arXiv id and pinned
                                                   community Hub models/datasets
  dataset  <ns>/superposition-toy-activations      sparse, probe (ID/OOD) and hierarchical
                                                   activations (parquet) + true W.npy
  space    <ns>/superposition-portal               docs/ as a static Space: interactive report
                                                   and transparent lesson figures

Only a frozen reference run is published (`reference/` must exist), so every number on the
Hub matches the lessons. `HF_TOKEN` is read from the environment or `.env`; it is never
printed. Needs `pip install -e ".[hf]"`.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_sources  # noqa: E402  (pinned Hub repos and arXiv ids, read the same way)

ROOT = Path(__file__).resolve().parent.parent
MODELS, REF = ROOT / "data" / "06_models", ROOT / "reference"
INPUTS = ROOT / "data" / "05_model_input"
GITHUB_REPO = "https://github.com/neeland/superposition"
PIPELINE = {
    "toy": "toy",
    "sae": "sae",
    "abs": "absorption",
    "tx": "transformer",
}  # model folder -> pipeline name
PAPER = {  # pipeline -> the paper(s) its models implement (full citations: Papers and Models.md)
    "toy": "Elhage et al. (2022), Toy Models of Superposition, https://transformer-circuits.pub/2022/toy_model/",
    "sae": (
        "Bricken et al. (2023); Gao et al. (2024, arXiv:2406.04093); Rajamanoharan et al. "
        "(2024, arXiv:2407.14435); Bussmann et al. (2024, arXiv:2412.06410; 2025, arXiv:2503.17547); "
        "Alemi et al. (2018, arXiv:1711.00464); Locatello et al. (2019, arXiv:1811.12359)"
    ),
    "absorption": (
        "Chanin et al. (2024, arXiv:2409.14507), A is for Absorption; "
        "Bussmann et al. (2025, arXiv:2503.17547), Matryoshka Sparse Autoencoders"
    ),
    "transformer": "Nanda et al. (2023), Progress measures for grokking via mechanistic interpretability, arXiv:2301.05217",
}
MODEL_ARXIV = {  # specific arXiv ids to attach in YAML tags so HF cross-links onto hf.co/papers
    "beta_vae": ["1711.00464", "1811.12359"],
    "abs_beta_vae": ["1711.00464", "1811.12359", "2409.14507"],
    "topk": ["2406.04093", "2501.16615"],
    "abs_topk": ["2406.04093", "2409.14507"],
    "batch_topk": ["2412.06410", "2501.16615"],
    "abs_batch_topk": ["2412.06410", "2409.14507"],
    "jumprelu": ["2407.14435", "2501.16615"],
    "abs_jumprelu": ["2407.14435", "2409.14507"],
    "matryoshka": ["2503.17547", "2501.16615"],
    "abs_matryoshka": ["2503.17547", "2409.14507"],
    "relu": ["2501.16615", "2410.11179"],
    "abs_relu": ["2409.14507"],
    "hierarchical": ["2409.14507", "2503.17547"],
    "grok": ["2301.05217"],
    "no_decay": ["2301.05217"],
    "squeeze_64": ["2301.05217"],
    "squeeze_16": ["2301.05217"],
}
COMMUNITY_COLLECTION_ITEMS = [  # shared community Hub repos this toolkit builds on or benchmarks
    ("model", "EleutherAI/pythia-70m-deduped"),
    ("model", "canrager/lm_sae"),
    ("model", "google/gemma-scope-2b-pt-res"),
    ("model", "adamkarvonen/saebench_gemma-2-2b_width-2pow12_date-0108"),
    ("model", "chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40"),
    ("dataset", "nyu-mll/glue"),
    ("dataset", "stanfordnlp/imdb"),
    ("dataset", "fancyzhx/ag_news"),
    ("space", "mib-bench/leaderboard"),
]


def load_env() -> None:
    """Read KEY=VALUE lines of .env into the environment (without overriding it)."""
    env = ROOT / ".env"
    for line in env.read_text().splitlines() if env.exists() else []:
        key, sep, value = line.partition("=")
        if sep and not key.strip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip())


def all_paper_ids() -> list[str]:
    """Every arXiv id in Papers and Models.md, preserving order."""
    return list(dict.fromkeys(hf_sources.ARXIV.findall((ROOT / "Papers and Models.md").read_text())))


def card(pipeline: str, model: str, bundle: dict, env: dict, ns: str | None) -> str:
    """Model card: paper citations (with arxiv: tags so HF lists it on hf.co/papers),
    reference metrics, PASS/FAIL reconciliation, and backlinks to our datasets and repo."""
    metrics = pd.read_csv(REF / "metrics.csv")
    metrics = metrics[metrics.model == model]
    rec = pd.read_csv(REF / "reconciliation.csv")
    rec = rec[rec.model == model]
    table = "\n".join(f"| `{r.metric}` | {r.value:.6g} |" for r in metrics.itertuples())
    status = (
        "\n".join(
            f"| `{r.metric}` | {r.expected} | {r.actual:.6g} | {r.status} | {r.source} |"
            for r in rec.itertuples()
        )  # fmt: skip
        or "| | | | not reconciled | no like-for-like published number |"
    )
    arxiv_ids = MODEL_ARXIV.get(model, [])
    tags = [
        "mechanistic-interpretability",
        "superposition",
        "sparse-autoencoder",
        "kedro",
        *(f"arxiv:{pid}" for pid in arxiv_ids),
    ]
    ds_line = (
        f"datasets:\n- {ns}/superposition-toy-activations\n"
        if ns and pipeline in ("sae", "absorption")
        else ""
    )
    paper_links = (
        "\n".join(
            f"- arXiv:{pid} ([Hugging Face paper page](https://huggingface.co/papers/{pid}))"
            for pid in arxiv_ids
        )
        or f"- {PAPER[pipeline]}"
    )
    return f"""---
library_name: pytorch
license: mit
{ds_line}tags: [{", ".join(tags)}]
---

# superposition · {pipeline} · {model}

`{model}` from the `{pipeline}` pipeline of the [**superposition**]({GITHUB_REPO}) benchmark
toolkit: each model reproduces a named paper's published result and reports PASS or FAIL.

- **Implements:** {PAPER[pipeline]}
- **Package version:** {env["version"]} · **commit:** `{env["commit"]}` · **frozen:** {env["frozen"]}
- **Trained on:** {env["device"]} ({env["platform"]}), {len(bundle["weights"])} seed(s)
- **Data:** generated by the pipeline from its seed (activations dataset: `superposition-toy-activations`)

## Linked papers on the Hub

{paper_links}

## Settings

```json
{json.dumps(bundle["config"], indent=2, default=str)}
```

## Reference metrics (mean over seeds; `_sd` = seed sd)

| Metric | Value |
| --- | --- |
{table}

## Reconciliation to the paper

| Metric | Published | This model | Status | Source |
| --- | --- | --- | --- | --- |
{status}

## Load

```python
from safetensors.numpy import load_file
weights = load_file("seed_0.safetensors")   # the state dict of seed 0, as NumPy arrays
```

The classes that read these weights are in `src/superposition/models/` of [{GITHUB_REPO}]({GITHUB_REPO}).
"""


def model_folders(env: dict, out: Path, ns: str | None) -> dict[str, Path]:
    """One folder per trained model: safetensors per seed, config.json, README.md.
    Refuses any checkpoint whose seed count disagrees with `reference/metrics.csv` (e.g. smoke)."""
    from safetensors.numpy import save_file

    ref_m = pd.read_csv(REF / "metrics.csv")
    expected_runs = {
        r.model: int(r.value) for r in ref_m[ref_m.metric == "n_runs"].itertuples()
    }
    folders = {}
    for path in sorted(MODELS.glob("*/*.pkl")):
        domain, model = path.parent.name, path.stem
        if domain not in PIPELINE:
            continue
        bundle = pickle.loads(path.read_bytes())
        if domain not in env["pipelines"] or not bundle["weights"]:
            continue  # only frozen pipelines; `neurons` has no weights
        if model in expected_runs and len(bundle["weights"]) != expected_runs[model]:
            print(
                f"skip model {model}: on-disk weights have {len(bundle['weights'])} seed(s), "
                f"reference expects {expected_runs[model]} (re-run at reference setup to push)"
            )
            continue
        folder = out / f"superposition-{PIPELINE[domain]}-{model}".replace("_", "-")
        folder.mkdir(parents=True)
        for r, w in enumerate(bundle["weights"]):
            save_file({k: np.ascontiguousarray(v) for k, v in w.items()},
                      folder / f"seed_{r}.safetensors")  # fmt: skip
        (folder / "config.json").write_text(json.dumps(bundle["config"], indent=2, default=str))
        (folder / "README.md").write_text(card(PIPELINE[domain], model, bundle, env, ns))
        folders[folder.name] = folder
    return folders


def dataset_folders(env: dict, out: Path) -> dict[str, Path]:
    """`superposition-results` (reference/ incl. stage1_pythia70m) and
    `superposition-toy-activations` (sparse, probe ID/OOD, and hierarchical parquet)."""
    results = out / "superposition-results"
    results.mkdir(parents=True)
    csv_files = []
    for f in sorted(REF.iterdir()):
        if f.is_file() and f.name != "README.md":
            (results / f.name).write_bytes(f.read_bytes())
            if f.suffix == ".csv":
                csv_files.append((f.stem, f.name))
    for lm_dir in sorted(REF.glob("stage1_*")):
        if not lm_dir.is_dir():
            continue
        (results / lm_dir.name).mkdir()
        for f in sorted(lm_dir.iterdir()):
            if f.is_file() and f.name != "README.md":
                (results / lm_dir.name / f.name).write_bytes(f.read_bytes())
                if f.suffix == ".csv":
                    csv_files.append((f"{lm_dir.name}_{f.stem}", f"{lm_dir.name}/{f.name}"))

    rec = pd.read_csv(REF / "reconciliation.csv")
    status = ", ".join(f"{n} {s}" for s, n in rec.status.value_counts().items())
    verdicts = "\n".join(
        f"| {r.pipeline}.{r.model} | {r.metric} | {r.expected:g} | {r.actual:.4g} | {r.status} |"
        for r in rec.itertuples()
    )
    papers = all_paper_ids()
    pins_rows = "\n".join(
        f"| {kind[:-1]} | [`{repo}`](https://huggingface.co/{'datasets/' if kind == 'datasets' else ''}{repo}) "
        f"| `{rev[:8]}` | {', '.join(sorted(set(w)))} |"
        for (kind, repo, rev), w in hf_sources.pins().items()
    )
    configs = "\n".join(f"  - config_name: {c}\n    data_files: {p}" for c, p in csv_files)
    tags = [
        "mechanistic-interpretability",
        "superposition",
        "sparse-autoencoder",
        "benchmark",
        "reproducibility",
        *(f"arxiv:{pid}" for pid in papers),
    ]
    (results / "README.md").write_text(
        f"""---
pretty_name: Superposition reference run {env["version"]}
license: mit
tags: [{", ".join(tags)}]
configs:
{configs}
---

# superposition · frozen reference run

Every metric, reconciliation, paired finding and Stage-1 real LLM pilot result of the
[**superposition**]({GITHUB_REPO}) learning portal and benchmark toolkit. Citing each paper's
`arXiv:` id in this card links this run onto the corresponding Hugging Face paper pages beside
the community's models, datasets and Spaces.

| | |
| --- | --- |
| Package version | `{env["version"]}` |
| Frozen | {env["frozen"]} (commit `{env["commit"]}`) |
| Device | {env["device"]} |
| Pipelines | {", ".join(env["pipelines"])} + Stage-1 Pythia-70M pilot |
| Reconciliation | {status} |

## Published results reconciled

| Model | Metric | Published | This run | Verdict |
| --- | --- | --- | --- | --- |
{verdicts}

## Community Hub models and datasets pinned in Stage 1

| Kind | Hub repo | Revision | Pinned in |
| --- | --- | --- | --- |
{pins_rows}

## Papers linked on the Hub

{chr(10).join(f"- arXiv:{p} ([paper page](https://huggingface.co/papers/{p}))" for p in papers)}
""",
        encoding="utf-8",
    )

    acts = out / "superposition-toy-activations"
    acts.mkdir(parents=True)
    sets = {}
    if (INPUTS / "sae_acts.pkl").exists():
        sets["sae"] = pickle.loads((INPUTS / "sae_acts.pkl").read_bytes())
    if (INPUTS / "probe_sets.pkl").exists():
        sets |= {
            f"probe_{k}": v
            for k, v in pickle.loads((INPUTS / "probe_sets.pkl").read_bytes()).items()
        }
    if (INPUTS / "abs_acts.pkl").exists():
        sets["hierarchical"] = pickle.loads((INPUTS / "abs_acts.pkl").read_bytes())
    for name, d in sets.items():
        pd.DataFrame({"x": list(d["x"]), "h": list(d["h"])}).to_parquet(acts / f"{name}.parquet")
    if "sae" in sets:
        np.save(acts / "W_sparse.npy", sets["sae"]["W"])
    if "hierarchical" in sets:
        np.save(acts / "W_hierarchical.npy", sets["hierarchical"]["W"])
    act_tags = [
        "mechanistic-interpretability",
        "superposition",
        "sparse-autoencoder",
        "arxiv:2409.14507",
        "arxiv:2502.16681",
        "arxiv:2503.17547",
    ]
    (acts / "README.md").write_text(
        f"---\npretty_name: Superposition toy and hierarchical activations\nlicense: mit\n"
        f"tags: [{', '.join(act_tags)}]\nconfigs:\n"
        + "".join(f"  - config_name: {n}\n    data_files: {n}.parquet\n" for n in sets)
        + f"---\n\n# superposition · toy and hierarchical activations\n\nGround-truth inputs `x`, "
        f"hidden activations `h = W x` and true directions (`W_sparse.npy`, `W_hierarchical.npy`) "
        f"from [{GITHUB_REPO}]({GITHUB_REPO}). `sae`: sparse toy model; `probe_train`, "
        f"`probe_test`, `probe_ood`: covariate shift splits (H1/H4); `hierarchical`: 4 parents + "
        f"16 mutually exclusive children in $m=8$ for feature absorption (H8).\n",
        encoding="utf-8",
    )
    return {results.name: results, acts.name: acts}


def space_folder(out: Path, ns: str | None) -> dict[str, Path]:
    """docs/ as a static Space (the report), linked back to our datasets and community models."""
    space = out / "superposition-portal"
    (space / "figures").mkdir(parents=True)
    for f in (ROOT / "docs").glob("*.html"):
        (space / f.name).write_bytes(f.read_bytes())
    for f in (ROOT / "lessons" / "figures").glob("*.png"):
        (space / "figures" / f.name).write_bytes(f.read_bytes())
    linked_models = [
        "EleutherAI/pythia-70m-deduped",
        "canrager/lm_sae",
        "google/gemma-scope-2b-pt-res",
    ]
    linked_datasets = [
        *(f"{ns}/{d}" for d in ("superposition-results", "superposition-toy-activations") if ns),
        "nyu-mll/glue",
        "stanfordnlp/imdb",
        "fancyzhx/ag_news",
    ]
    models_yaml = "\n".join(f"  - {m}" for m in linked_models)
    datasets_yaml = "\n".join(f"  - {d}" for d in linked_datasets)
    (space / "README.md").write_text(
        f"---\ntitle: Superposition portal\nemoji: 🔬\ncolorFrom: blue\ncolorTo: indigo\n"
        f"sdk: static\npinned: false\nlicense: mit\n"
        f"models:\n{models_yaml}\ndatasets:\n{datasets_yaml}\n"
        f"tags: [mechanistic-interpretability, superposition, sparse-autoencoder, "
        f"arxiv:2301.05217, arxiv:2409.14507, arxiv:2502.16681, arxiv:2503.09532, arxiv:2503.17547]\n"
        f"---\n\nInteractive report of the [**superposition**]({GITHUB_REPO}) benchmark toolkit: "
        f"the debate, VAE-to-SAE Rate-Distortion bridge, feature absorption, transformer squeeze, "
        f"and Stage-1 Pythia-70M pilot.\n",
        encoding="utf-8",
    )
    return {space.name: space}


def sync_collection(api, ns: str, own_items: list[tuple[str, str]], public: bool) -> str:
    """Create or update a Hugging Face Collection linking our repos alongside community repos."""
    slug_prefix = "superposition-mechanistic-interpretability"
    cols = [c for c in api.list_collections(owner=ns) if slug_prefix in c.slug]
    col = (
        cols[0]
        if cols
        else api.create_collection(
            title="Superposition & Mechanistic Interpretability",
            namespace=ns,
            description=(
                "Superposition & SAE benchmark runs (Elhage 2022, Nanda 2023, Matryoshka, "
                "beta-VAE) linked with the shared community models and datasets."
            ),
            private=not public,
            exists_ok=True,
        )
    )
    existing = {(it.item_type, it.item_id) for it in col.items}
    for item_type, item_id in [*own_items, *COMMUNITY_COLLECTION_ITEMS]:
        if (item_type, item_id) not in existing:
            api.add_collection_item(
                collection_slug=col.slug, item_id=item_id, item_type=item_type, exists_ok=True
            )
    return f"https://huggingface.co/collections/{col.slug}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--push", action="store_true", help="upload (default: dry run)")
    ap.add_argument("--public", action="store_true", help="make the repos public")
    ap.add_argument(
        "--collection",
        action="store_true",
        help="also create/update a Hub Collection linking our repos with community models/datasets",
    )
    ap.add_argument(
        "--results-only",
        action="store_true",
        help="publish only `superposition-results` and `superposition-portal` (from frozen reference/ & docs/)",
    )
    args = ap.parse_args()
    if not (REF / "environment.json").exists():
        print("No reference/ run to publish: kedro run, then scripts/freeze_reference.py")
        return 1
    load_env()
    env = json.loads((REF / "environment.json").read_text())
    ns = os.environ.get("HF_NAMESPACE")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        ds = dataset_folders(env, out)
        if args.results_only:
            plan = [
                ("dataset", {"superposition-results": ds["superposition-results"]}),
                ("space", space_folder(out, ns)),
            ]
        else:
            plan = [
                ("model", model_folders(env, out / "m", ns)),
                ("dataset", ds),
                ("space", space_folder(out, ns)),
            ]
        if not args.push:
            for kind, folders in plan:
                for name, folder in folders.items():
                    files = ", ".join(sorted(f.name for f in folder.rglob("*") if f.is_file()))
                    print(f"{kind:8} {name}: {files}")
            print(
                f"\nPaper backlinks: {len(all_paper_ids())} arXiv ids; "
                f"pinned community Hub repos: {len(hf_sources.pins())}."
            )
            print("Dry run. Add --push to upload (private unless --public; --collection links Hub community repos).")
            return 0
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        ns = ns or api.whoami()["name"]
        # Re-render cards with resolved namespace so cross-links carry the exact <ns>/... ids
        out2 = out / "resolved"
        ds2 = dataset_folders(env, out2)
        if args.results_only:
            plan = [
                ("dataset", {"superposition-results": ds2["superposition-results"]}),
                ("space", space_folder(out2, ns)),
            ]
        else:
            plan = [
                ("model", model_folders(env, out2 / "m", ns)),
                ("dataset", ds2),
                ("space", space_folder(out2, ns)),
            ]
        own_items = []
        for kind, folders in plan:
            for name, folder in folders.items():
                repo = f"{ns}/{name}"
                api.create_repo(repo, repo_type=kind, private=not args.public, exist_ok=True,
                                space_sdk="static" if kind == "space" else None)  # fmt: skip
                api.upload_folder(repo_id=repo, repo_type=kind, folder_path=folder,
                                  commit_message=f"superposition {env['version']} ({env['commit']})")  # fmt: skip
                prefix = {"model": "", "dataset": "datasets/", "space": "spaces/"}[kind]
                print(f"pushed https://huggingface.co/{prefix}{repo}")
                own_items.append((kind, repo))
        if args.collection:
            url = sync_collection(api, ns, own_items, public=args.public)
            print(f"collection {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
