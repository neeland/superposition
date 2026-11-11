# `pipelines/probing/`

Dense against k-sparse probes, in distribution and under covariate shift. Run: `kedro run --pipeline probing`.

```mermaid
flowchart LR
    src["sparse.toy_model"] --> sets["sample_probe_sets<br/>train, test, shifted"] --> fit["<ns>.fit<br/>models/probes.py"]
    dict["<dictionary>.sae_model"] --> fit
    fit --> ev["<ns>.evaluate<br/>AUROC"] --> rec["<ns>.reconcile"]
    fit --> fig["<ns>.figures"]
    ev --> cmp["compare_probes<br/>paired gaps over tasks"]
    init["__init__.py"]
```

| File | Holds |
| --- | --- |
| `__init__.py` | `MODELS`, the node functions and `create_pipeline` |
