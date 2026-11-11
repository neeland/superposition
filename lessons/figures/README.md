# `lessons/figures/`

Figures the lessons embed, copied from the reference run by `scripts/export_figures.py` (run
by `scripts/freeze_reference.py`). Never drawn or edited by hand.

```mermaid
flowchart LR
    run["data/08_reporting/<pipeline>/"] -- "export_figures.py" --> figs["NN-name (png)"] --> decks["lessons/NN Title.md"]
```

| File | Holds |
| --- | --- |
| `*.png` | named NN-name: a figure of lesson `NN`, transparent so it reads on light and dark pages |
