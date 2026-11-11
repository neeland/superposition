# `pipelines/`

One Kedro pipeline per question, one namespace per model. `common.py` wires the four nodes every
model shares; each pipeline adds its data node and a compare node.

```mermaid
flowchart LR
    common["common.py<br/>fit → evaluate → figures, reconcile"]
    toy["toy/<br/>linear, dense, sparse, very_sparse"] -- "sparse.toy_model" --> sae["sae/<br/>neurons, relu, topk"]
    toy -- "sparse.toy_model" --> probing["probing/<br/>dense_probe, neuron_k1, sae_k1, sae_k5"]
    sae -- "neurons / topk .sae_model" --> probing
    tx["transformer/<br/>grok, no_decay"]
    common -.-> toy & sae & probing & tx
    init["__init__.py"]
```

| File | Holds |
| --- | --- |
| `__init__.py` | the pipeline order |
| `common.py` | `model_pipeline` (the shared four nodes), `seed_metrics` (mean and sd over seeds), `with_mlflow` |
| `toy/`, `sae/`, `probing/`, `transformer/` | each pipeline: its `MODELS`, evaluate, figures and compare functions |
