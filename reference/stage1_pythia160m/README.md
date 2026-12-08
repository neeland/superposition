# `reference/stage1_pythia160m/`

Frozen Stage-1 scaled real language-model benchmark (`scripts/colab_run.sh stage1_pythia160m`
on Google Colab Tesla T4 GPU, `scripts/run_stage1_lm.py`) on
`EleutherAI/pythia-160m-deduped` (Layer 8 `resid_post`, BOS excluded, **16 public NLP tasks**,
$k \in \lbrace 1, 16 \rbrace$), comparing dense probe, k-sparse neurons, both-poles neurons (H4),
a fitted β-VAE (H7), and all 6 matched-L0 16k-width SAEBench architectures
(`Standard ReLU`, `TopK`, `BatchTopK`, `JumpReLU`, `MatryoshkaBatchTopK`, `Gated`).

```mermaid
flowchart LR
    colab["scripts/colab_run.sh<br/>Tesla T4 GPU"] --> lm["scripts/run_stage1_lm.py<br/>16 tasks · k=1,16"]
    lm --> rows["stage1_rows.csv"]
    lm --> board["leaderboard.csv"]
    lm --> find["findings.csv<br/>findings_k1.csv · findings_k16.csv"]
    lm --> meta["stage1_meta.json"]
    board & find & meta --> docs["docs/index.html"]
```

- `stage1_rows.csv` — per-task ID and OOD AUROC across 16 tasks for all 19 probing arms.
- `leaderboard.csv` — mean and sd AUROC across all 16 tasks.
- `findings.csv` / `findings_k16.csv` / `findings_k1.csv` — paired 95% intervals, Cohen's $d_z$, win-rates, and Holm-adjusted verdicts on OOD loss (`1 - AUROC`).
- `stage1_meta.json` — model, layer, hook, task count, $k$ values, and real LLM Rate-Distortion per dictionary.
