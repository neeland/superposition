# `superposition` package

The Kedro project: pipelines that fit each model, score it and reconcile it to its paper, plus
the shared pieces they use. Run with `kedro run` (or `python -m superposition`).

```mermaid
flowchart TD
    main["__main__.py<br/>python -m entry"] --> registry["pipeline_registry.py<br/>toy, sae, probing, transformer"]
    settings["settings.py<br/>config loader + hooks"] --> registry
    registry --> pipes["pipelines/<br/>one namespace per model"]
    pipes --> models["models/<br/>model code"]
    pipes --> metrics["metrics.py<br/>explained variance, MCC"]
    pipes --> benchmarks["benchmarks.py<br/>PASS/FAIL vs paper"]
    pipes --> findings["findings.py<br/>are gaps real?"]
    pipes --> plots["plots.py<br/>figures"]
    subgraph tracking["Tracking hooks (settings.py)"]
        hooks["hooks.py<br/>MLflow figures + curves, audit trail"]
        wandb["wandb_hook.py<br/>W&B run per pipeline"]
        tlog["training_log.py<br/>training curves"]
    end
    pipes -. node outputs .-> tracking
    tlog --> hooks
    tlog --> wandb
    nb["notebook.py<br/>run pipelines from Jupyter"] --> registry
    init["__init__.py<br/>__version__"]
```

| File | Role |
| --- | --- |
| `__init__.py` | the package version: the single source, carried into every frozen run and model card |
| `__main__.py` | `python -m superposition` behaves like `kedro run` |
| `settings.py` | config loader (soft-merged parameters) and the hooks |
| `pipeline_registry.py` | registers `toy`, `sae`, `probing`, `transformer` and their sum |
| `benchmarks.py` | `reconcile`: published value against ours, with numeric, `2sd` and `2se` tolerances |
| `findings.py` | paired gaps with 95% intervals and Holm-adjusted verdicts |
| `metrics.py` | explained variance, max cosine and MCC, mean and sd over seeds |
| `plots.py` | every figure (transparent, readable on light and dark pages) |
| `hooks.py` | `MlflowFigureHook` (figures, training curves) and `AuditHook` (seconds and output sizes per step) |
| `training_log.py` | turns a fit node's history into one long table of curves |
| `wandb_hook.py` | optional W&B logging (no-op unless `WANDB_PROJECT` is set) |
| `notebook.py` | run and inspect pipelines from a notebook |
