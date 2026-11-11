# `docs/`

The report: one HTML page, visual first, every block expands for detail, with links straight
to the systems the work runs on (MLflow, Hugging Face, AWS, W&B). Published as a Hugging Face
static Space by `scripts/push_to_hub.py`.

```mermaid
flowchart LR
    debate["debate.yml<br/>sources, definitions, claims,<br/>hypotheses, staged plan"] --> build["scripts/build_docs.py"]
    ref["reference/<br/>frozen run"] --> build
    build --> page["index.html<br/>plotly, click to expand"]
    page --> space["Hugging Face Space"]
    skill["/form-hypothesis"] --> debate
```

| File | Holds |
| --- | --- |
| `debate.yml` | the debate as data; every claim has a copied quote, a source and a status |
| `index.html` | generated: never edit by hand |
