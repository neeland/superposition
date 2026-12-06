# `pipelines/`

One Kedro pipeline per question, one namespace per model. `common.py` wires the four nodes every
model shares; each pipeline adds its data node and a compare node.

```mermaid
flowchart LR
    common["common.py<br/>fit → evaluate → figures, reconcile"]
    toy["toy/<br/>linear, dense, sparse, very_sparse, correlated, hierarchical"] -- "sparse.toy_model" --> sae["sae/<br/>neurons, beta_vae, relu, topk, batch_topk, jumprelu, matryoshka"]
    toy -- "sparse.toy_model" --> probing["probing/<br/>dense, neuron_k1, neuron_poles_k1, beta_vae_k1, sae_k1/k5, batch_topk/jumprelu/matryoshka"]
    toy -- "hierarchical.toy_model" --> absorption["absorption/<br/>abs_* hierarchical dictionaries (H8)"]
    sae -- "dictionary .sae_model" --> probing
    tx["transformer/<br/>grok, no_decay, squeeze_64, squeeze_16"]
    common -.-> toy & sae & probing & absorption & tx
    init["__init__.py"]
```

| File | Holds |
| --- | --- |
| `__init__.py` | the pipeline order |
| `common.py` | `model_pipeline` (the shared four nodes), `seed_metrics` (mean and sd over seeds), `with_mlflow` |
| `toy/`, `sae/`, `probing/`, `absorption/`, `transformer/` | each pipeline: its `MODELS`, evaluate, figures and compare functions |
