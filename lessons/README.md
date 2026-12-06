# `lessons/`

Marp slide decks, one per pipeline, plus lesson 00: the slide version of the report
(`docs/index.html`). They render on GitHub and the wiki; slides:
`npx @marp-team/marp-cli@4.5.1 --html -s lessons`.

```mermaid
flowchart LR
    ref["reference/"] -- "fill_results.py" --> decks["NN Title.md"]
    run["data/08_reporting"] -- "export_figures.py" --> figs["figures/"] --> decks
    debate["docs/debate.yml"] -. questions .-> decks
    decks --> wiki["wiki · slides"]
```

| File | Lesson |
| --- | --- |
| `00 Quickstart - The Debate.md` | the question, definitions, what reproduces, hypotheses |
| `01 Toy Models of Superposition.md` | Elhage et al. (2022) |
| `02 Sparse Autoencoders.md` | ReLU, TopK and the neuron basis against true features |
| `03 Sparse Probing.md` | dense against sparse probes under shift |
| `04 Transformer Mechanics.md` | Nanda et al. (2023): grokking, Fourier features, clean units, MLP squeeze (H2) |
| `05 VAEs to Modern SAEs.md` | Disentangled VAEs to JumpReLU, BatchTopK and Matryoshka SAEs: Rate-Distortion, identifiability and absorption (H7–H9) |
| `figures/` | figures exported from the reference run |
