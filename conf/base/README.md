# `conf/base/`: the reference setup

Every setting the pipelines read. Benchmarks apply only here (`reference_setup: true`); other
environments override single keys (parameters are soft-merged).

```mermaid
flowchart LR
    p["parameters.yml<br/>reference_setup"] --> run((kedro run))
    pt["parameters_toy.yml"] --> run
    ps["parameters_sae.yml"] --> run
    pa["parameters_absorption.yml"] --> run
    pp["parameters_probing.yml"] --> run
    px["parameters_transformer.yml"] --> run
    ps1["parameters_stage1.yml<br/>pinned Hub repos"] --> run
    pb["parameters_benchmarks.yml<br/>published values"] --> run
    c["catalog.yml<br/>dataset factories"] --> run
    ml["mlflow.yml"] --> run
```

| File | Holds |
| --- | --- |
| `parameters.yml` | `reference_setup` |
| `parameters_toy.yml`, `parameters_sae.yml`, `parameters_absorption.yml`, `parameters_probing.yml`, `parameters_transformer.yml`, `parameters_stage1.yml` | each model's settings and pinned Stage-1 Hugging Face Hub revisions, with the paper they follow |
| `parameters_benchmarks.yml` | published values, tolerances and their source; `published`: language-model results with a like-for-like verdict |
| `catalog.yml` | dataset factories for every namespace of every pipeline |
| `mlflow.yml` | kedro-mlflow tracking (SQLite `mlflow.db`) |
