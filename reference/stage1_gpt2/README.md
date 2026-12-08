# `reference/stage1_gpt2/`

Frozen Stage-1 real language-model run (`scripts/colab_run.sh stage1_gpt2` on Google Colab
Tesla T4 GPU, `scripts/run_stage1_lm.py`) on `openai-community/gpt2` (Layer 8 `resid_post`,
5 public NLP tasks including SST-2 → IMDb OOD transfer), comparing dense probe, k-sparse
neurons, both-poles neurons (H4), a fitted β-VAE (H7), and OpenAI's public TopK SAEs
(`32k` and `128k`, Gao et al. 2024).

```mermaid
flowchart LR
    colab["scripts/colab_run.sh<br/>Tesla T4 GPU"] --> lm["scripts/run_stage1_lm.py"]
    lm --> rows["stage1_rows.csv"]
    lm --> board["leaderboard.csv"]
    lm --> find["findings.csv"]
    lm --> meta["stage1_meta.json"]
    board & find & meta --> docs["docs/index.html"]
```

- `stage1_rows.csv` — per-task ID and OOD AUROC for all 6 probing arms.
- `leaderboard.csv` — mean and sd AUROC across the 5 tasks.
- `findings.csv` — paired 95% intervals and Holm-adjusted verdicts on OOD loss (`1 - AUROC`).
- `stage1_meta.json` — model, layer, hook, sample count, $k$, and real LLM Rate-Distortion per dictionary.
