# `conf/smoke/`

`kedro run --env smoke`: a few hundred steps and two seeds, under a minute; used by CI.

```mermaid
flowchart LR
    base[conf/base] --> smoke["parameters.yml<br/>steps, epochs, seeds"] --> run((kedro run --env smoke))
```

| File | Overrides |
| --- | --- |
| `parameters.yml` | steps, epochs, sample sizes and seeds per pipeline; `reference_setup: false` |
