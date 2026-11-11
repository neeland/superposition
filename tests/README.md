# `tests/`

`pytest -q`: fast checks of the models' defining properties, the scoring rules, reconciliation,
findings, the debate map, and that the lessons and README agree with `reference/`. The smoke run
(`kedro run --env smoke`) covers the pipelines end to end.

```mermaid
flowchart LR
    t["test_core.py"] --> m[metrics + findings]
    t --> mod[models: toy, SAE, probes, transformer]
    t --> rec[reconciliation + tolerances]
    t --> doc[debate.yml + fill_results vs reference/]
```

| File | Covers |
| --- | --- |
| `test_core.py` | all unit and consistency tests |
