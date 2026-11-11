# `pipelines/sae/`

Dictionaries of the `sparse` toy model's activations, scored against its true features. Run: `kedro run --pipeline sae`.

```mermaid
flowchart LR
    src["sparse.toy_model"] --> acts["sample_activations"] --> fit["<ns>.fit<br/>models/sae.py"]
    fit --> ev["<ns>.evaluate<br/>MCC, explained variance, L0"] --> rec["<ns>.reconcile"]
    fit --> fig["<ns>.figures"]
    ev --> cmp["compare_dictionaries<br/>paired gaps over true features"]
    init["__init__.py"]
```

| File | Holds |
| --- | --- |
| `__init__.py` | `MODELS`, the node functions and `create_pipeline` |
