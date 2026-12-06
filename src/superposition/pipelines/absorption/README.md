# `pipelines/absorption/`

Feature absorption on hierarchical parent-child activations (`hierarchical.toy_model`, H8):
compares `neurons`, `beta_vae`, `relu`, `topk`, `batch_topk`, `jumprelu` and `matryoshka` on
parent recovery, child recovery and parent-feature absorption (Chanin et al. 2024; Bussmann et
al. 2025).

```mermaid
flowchart LR
    toy["hierarchical.toy_model"] --> prep["sample_hierarchical_activations<br/>__init__.py"]
    prep --> fit["<ns>.fit<br/>sae.fit"]
    fit --> eval["<ns>.evaluate"]
    eval --> figs["<ns>.figures"]
    eval --> recon["<ns>.reconcile"]
    eval --> comp["compare_absorption<br/>abs_findings, abs_comparison_figures"]
```

- `__init__.py` — pipeline definition, per-seed hierarchical evaluation and absorption comparison.
