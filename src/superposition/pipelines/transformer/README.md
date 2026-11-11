# `pipelines/transformer/`

Nanda et al. (2023): train the transformer, read off its Fourier features, score neurons and SAE latents. Run: `kedro run --pipeline transformer`.

```mermaid
flowchart LR
    fit["<ns>.fit<br/>models/transformer.py"] --> mech["<ns>.mechanics<br/>neuron FVE, spectrum, SAE latents"]
    mech --> ev["<ns>.evaluate<br/>accuracy, clean shares"] --> rec["<ns>.reconcile"]
    mech --> fig["<ns>.figures"]
    ev --> cmp["compare_transformers<br/>leaderboard, findings"]
    init["__init__.py"]
```

| File | Holds |
| --- | --- |
| `__init__.py` | `MODELS`, the node functions and `create_pipeline` |
