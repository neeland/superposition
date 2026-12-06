# `reference/`

The frozen reference run: the single source of every number in the lessons, the README, the
report and the Hugging Face cards. Written by `scripts/freeze_reference.py`; never edit by hand.

```mermaid
flowchart LR
    run["kedro run<br/>data/08_reporting"] --> freeze["scripts/freeze_reference.py"] --> ref["reference/"]
    ref --> fill["fill_results.py<br/>lessons, README"]
    ref --> docs["build_docs.py<br/>docs/index.html"]
    ref --> hub["push_to_hub.py<br/>Hugging Face"]
```

| File | Holds |
| --- | --- |
| `metrics.csv` | every metric of every model |
| `reconciliation.csv` | paper value, this repo's value, tolerance, PASS/FAIL, source |
| `*_findings.csv` | one per pipeline (toy, sae, probe, abs, tx): which gaps between methods are real; per-model findings |
| `environment.json` | date, commit, device, package version, frozen pipelines and dependency versions |
