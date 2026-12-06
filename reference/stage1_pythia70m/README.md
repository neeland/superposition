# `reference/stage1_pythia70m/`

Frozen Stage-1 real language-model pilot (`scripts/run_stage1_lm.py`) on
`EleutherAI/pythia-70m-deduped` (Layer 3 residual stream, 5 public NLP tasks including
SST-2 → IMDb OOD transfer), comparing dense probe, k-sparse neurons, both-poles neurons (H4),
a fitted β-VAE (H7), and 4 public SAEBench SAEs (`Standard ReLU`, `TopK`, `Gated`, `P-Anneal`).

```mermaid
flowchart LR
    lm["scripts/run_stage1_lm.py"] --> rows["stage1_rows.csv"]
    lm --> board["leaderboard.csv"]
    lm --> find["findings.csv"]
    lm --> meta["stage1_meta.json"]
    board & find & meta --> docs["docs/index.html"]
```

- `stage1_rows.csv` — per-task ID and OOD AUROC for all 8 probing arms.
- `leaderboard.csv` — mean and sd AUROC across the 5 tasks.
- `findings.csv` — paired 95% intervals and Holm-adjusted verdicts on OOD loss (`1 - AUROC`).
- `stage1_meta.json` — model, layer, sample count, $k$, and real LLM Rate-Distortion per dictionary.
