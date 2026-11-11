# `pipelines/toy/`

Elhage et al. (2022): how many features does each toy model represent, and do they interfere? Run: `kedro run --pipeline toy`.

```mermaid
flowchart LR
    fit["<ns>.fit<br/>models/toy.py"] --> ev["<ns>.evaluate<br/>features represented, D*"] --> rec["<ns>.reconcile"]
    fit --> fig["<ns>.figures<br/>W^T W, norms"]
    ev --> cmp["compare_toy_models<br/>leaderboard, findings"]
    init["__init__.py"]
```

| File | Holds |
| --- | --- |
| `__init__.py` | `MODELS`, the node functions and `create_pipeline` |
