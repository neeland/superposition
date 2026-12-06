# Experiment Decisions & Findings

Decisions made while building the cutting-edge Stage-0 experiments (H2, H3, H4, H7, H8, H9)
and Stage-1 real LLM runner, plus key takeaways from the frozen reference run.

## Key Experimental Findings (Frozen Reference Run)

### 1. H3 — Correlated vs Hierarchical Toy Superposition (`toy`)
- **Correlated pairs** (`n_groups = 10` in $m = 5$) represent more features than independent `sparse` (11.0 vs 9.2), with higher within-group interference (0.175) than across-group (0.104).
- **Hierarchical trees** (4 parents + 16 mutually exclusive children in $m = 8$) represent all 20.0 features, with *lower* within-tree interference (0.044) than across-tree (0.113): because a child co-occurs with its parent, the network keeps parent and child directions nearly orthogonal and packs unrelated trees together.

### 2. H7 & H9 — Disentangled $\beta$-VAE vs Modern SAEs on Rate-Distortion & Identifiability (`sae`)
- `beta_vae` sits at the **lowest coding rate** (8.6 bits KL rate) with 99.1% explained variance — proving that Rate-Distortion optimality alone does *not* imply ground-truth feature recovery!
- Its ground-truth MCC (0.902 on `sae`, 0.774 on `abs`) significantly trails sparse dictionaries (`relu` 0.998, `topk` 1.000; Holm-adjusted real gap), and its cross-seed shared fraction drops to 42.1% on `sae` and **5.0% on `abs`** — directly reproducing Locatello et al. (2019) alongside Paulo & Belrose (2025).

### 3. H1 & H4 — Why `BatchTopK` Closes the OOD Probing Gap (`probing`)
- Under covariate shift (`p_active_ood = 0.3`, 3x more active features per input), fixed `TopK` (`sae_k1` AUROC 0.639, `sae_k5` 0.649) loses to `dense_probe` (0.676) because hard $k=2$ truncates denser OOD inputs.
- **`batch_topk_k1` reaches 0.675 OOD AUROC** — indistinguishable from `dense_probe` (gap 0.001, `p_holm = 1.0`) — because its EMA threshold adapts per-example $L_0$ dynamically at OOD inference time.
- Splitting raw neurons into positive and negative poles (`neuron_poles_k1`, H4) gives 0.618 vs `neuron_k1` 0.621 (not distinguishable) on superposed toy activations.

### 4. H8 — Feature Absorption and Matryoshka SAEs (`absorption`)
- On hierarchical parent-child features, fixed `TopK` (`abs_topk`, 80.4% absorption) and direct-$L_0$ `JumpReLU` (`abs_jumprelu`, 75.0% absorption) suffer severe **feature absorption** (confirming Chanin et al. 2024): parent latents fail to fire whenever a child is present.
- Adaptive-rate `BatchTopK` (10.1% absorption) and nested-width **`Matryoshka`** (15.0% absorption, parent MCC 0.904 vs TopK 0.844) dramatically reduce absorption at half the coding rate of $L_1$ `ReLU` (13.1 bits vs 29.6 bits).

### 5. H2 — Transformer MLP Squeeze (`transformer`)
- Narrowing the modular-addition transformer MLP from $d_{\text{mlp}}=512$ (`grok`, 100.0% test acc, 73.0% clean neurons) down to $d_{\text{mlp}}=64$ (`squeeze_64`, 8x narrower) and $d_{\text{mlp}}=16$ (`squeeze_16`, 32x narrower) under the exact Nanda et al. (2023) recipe (40,000 epochs, `weight_decay = 1.0`, 3 seeds) **breaks the grokking phase transition itself**.
- Both squeezed models memorize the training pairs (`train_loss = 2.83e-5` / `7.52e-3`) while stalling at **29.3%** and **28.7%** test accuracy (matching `no_decay` 26.7%). Clean single-frequency neurons collapse from **73.0% → 1.0% → 0.0%**, and an overcomplete 256-latent TopK SAE (EV = 0.992 on `squeeze_16`) still finds **0.0%** single-frequency latents.
- Takeaway for the Goodfire vs superposition debate: under extreme capacity squeeze on an algorithmic task, the network falls into memorization rather than producing either coarser single-frequency units or unpackable superposed Fourier features. Testing intermediate widths ($d_{\text{mlp}} = 128, 256$) near the phase boundary is the sharp next step.

### 6. Stage-1 Real LLM Pilot — `EleutherAI/pythia-70m-deduped` Layer 3 (`reference/stage1_pythia70m/`)
- Executed `scripts/run_stage1_lm.py` on 5 real public NLP tasks (`SST-2 → IMDb` OOD sentiment shift + 4 `AG News` topics, 512 samples/split, $k=16$), comparing `dense_probe`, `neuron_k16`, `neuron_poles_k16` (H4), a 1500-step `beta_vae_k16` fitted on the same residual activations (H7), and 4 public SAEBench SAEs (`Standard ReLU`, `TopK`, `Gated`, `P-Anneal`).
- **Probing OOD AUROC:** `dense_probe` 0.910 > `saebench_topk_k16` 0.898 > `neuron_k16` 0.885 > `saebench_gated_k16` 0.882 > `neuron_poles_k16` 0.874 > `beta_vae_k16` 0.865 > `saebench_panneal_k16` 0.843 > `saebench_relu_k16` 0.815.
- On the strict OOD shift (`SST-2 → IMDb`), `saebench_topk_k16` (0.737) nearly matched `dense_probe` (0.751) and beat raw neurons (0.707), while `saebench_relu_k16` collapsed to 0.498 (chance).
- With $n=5$ tasks, Holm-adjusted p-values honestly report `not distinguishable` across pairs — directly illustrating why Kantamneni et al. (2025) required 113 datasets for statistical power.

## Architectural & Engineering Decisions

- **Unique namespaces across all pipelines**: `absorption` prefixes its namespaces `abs_*` so `reference/metrics.csv` and `fill_results.py` keys never collide with `sae`.
- **Data Catalog in notebooks**: `src/superposition/notebook.py` loads `leaderboard`, `findings`, `reconciliation`, and `metrics` via `KedroSession.load_context().catalog.load(...)`.
- **Stage 1 LM script (`scripts/run_stage1_lm.py`)**: validated end-to-end on `EleutherAI/pythia-70m-deduped` locally; Gemma-2-2B / Gemma-2-9B scaling is ready for AWS SageMaker (`scripts/sagemaker_stage1.sh`, dry-run checked; not yet launched on AWS billing) or Colab GPU.
