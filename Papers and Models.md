# Papers and Models

What the work rests on, and what of it is public. Citations and quotes: [`docs/debate.yml`](./docs/debate.yml); published numbers: [`conf/base/parameters_benchmarks.yml`](./conf/base/parameters_benchmarks.yml). Everything here was read from fetched text (Exa; arXiv PDFs indexed by `scripts/research.py`; Hugging Face Hub API verified on 2026-12-07), never from memory.

Each arXiv paper links its [Hugging Face paper page](https://huggingface.co/papers) where the Hub has one: it lists the Hub datasets, models and Spaces from the community that cite the paper. `python3 scripts/hf_sources.py` prints, for every paper and every pinned Hub model/dataset, what the Hub holds today (pins that still resolve, row counts, and community repos citing each paper).

## Papers and posts

| Source | Hub page | Kind | What it is used for | Code |
| --- | --- | --- | --- | --- |
| [Elhage et al. (2022), Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/) | — | article | lesson 01: the ReLU output model, correlated features, read-outs | Colab linked from the article |
| [Bricken et al. (2023), Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features) | — | article | lesson 02: ReLU + L1 SAE | |
| [Nanda et al. (2023), Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217) (`arXiv:2301.05217`) | [hf.co/papers/2301.05217](https://huggingface.co/papers/2301.05217) | ICLR | lesson 04: transformer, Fourier features, clean neurons | [neelnanda.io/grokking-paper](https://neelnanda.io/grokking-paper) |
| [Gurnee et al. (2023), Finding Neurons in a Haystack](https://arxiv.org/abs/2305.01610) (`arXiv:2305.01610`) | [hf.co/papers/2305.01610](https://huggingface.co/papers/2305.01610) | preprint | lesson 03: k-sparse probes on neurons | |
| [Gao et al. (2024), Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093) (`arXiv:2406.04093`) | [hf.co/papers/2406.04093](https://huggingface.co/papers/2406.04093) | preprint | lesson 02: TopK SAE | |
| [Rajamanoharan et al. (2024), Jumping Ahead: JumpReLU SAEs](https://arxiv.org/abs/2407.14435) (`arXiv:2407.14435`) | [hf.co/papers/2407.14435](https://huggingface.co/papers/2407.14435) | preprint | lesson 05: JumpReLU STE + direct L0 sparsity | |
| [Lieberum et al. (2024), Gemma Scope](https://arxiv.org/abs/2408.05147) (`arXiv:2408.05147`) | [hf.co/papers/2408.05147](https://huggingface.co/papers/2408.05147) | preprint | stages 1 to 3: public residual-stream SAEs on Gemma 2 | |
| [Chanin et al. (2024), A is for Absorption](https://arxiv.org/abs/2409.14507) (`arXiv:2409.14507`) | [hf.co/papers/2409.14507](https://huggingface.co/papers/2409.14507) | preprint | lesson 05 & `absorption` pipeline: feature splitting and absorption | |
| [Ayonrinde et al. (2024), Interpretability as Compression (MDL-SAEs)](https://arxiv.org/abs/2410.11179) (`arXiv:2410.11179`) | [hf.co/papers/2410.11179](https://huggingface.co/papers/2410.11179) | preprint | lesson 05: MDL / compression framing of SAEs | |
| [Bussmann et al. (2024), BatchTopK Sparse Autoencoders](https://arxiv.org/abs/2412.06410) (`arXiv:2412.06410`) | [hf.co/papers/2412.06410](https://huggingface.co/papers/2412.06410) | preprint | lesson 05: BatchTopK adaptive per-sample L0 | [bartbussmann/BatchTopK](https://github.com/bartbussmann/BatchTopK) |
| [Paulo & Belrose (2025), SAEs Trained on the Same Data Learn Different Features](https://arxiv.org/abs/2501.16615) (`arXiv:2501.16615`) | [hf.co/papers/2501.16615](https://huggingface.co/papers/2501.16615) | preprint | lesson 05: cross-seed dictionary stability (C15, H9) | |
| [Leask et al. (2025), SAEs Do Not Find Canonical Units of Analysis](https://arxiv.org/abs/2502.04878) (`arXiv:2502.04878`) | [hf.co/papers/2502.04878](https://huggingface.co/papers/2502.04878) | ICLR | lesson 05: SAE stitching & meta-SAEs (Identifiability) | |
| [Kantamneni et al. (2025), Are Sparse Autoencoders Useful? A Case Study in Sparse Probing](https://arxiv.org/abs/2502.16681) (`arXiv:2502.16681`) | [hf.co/papers/2502.16681](https://huggingface.co/papers/2502.16681) | ICML | lesson 03; stages 1 and 2 | [JoshEngels/SAE-Probes](https://github.com/JoshEngels/SAE-Probes), [sae-probes/sae-probes](https://github.com/sae-probes/sae-probes) |
| [Karvonen et al. (2025), SAEBench](https://arxiv.org/abs/2503.09532) (`arXiv:2503.09532`) | [hf.co/papers/2503.09532](https://huggingface.co/papers/2503.09532) | ICML | stage 1: eight SAE evaluations, 200+ SAEs | [adamkarvonen/SAEBench](https://github.com/adamkarvonen/SAEBench) |
| [Bussmann et al. (2025), Matryoshka Sparse Autoencoders](https://arxiv.org/abs/2503.17547) (`arXiv:2503.17547`) | [hf.co/papers/2503.17547](https://huggingface.co/papers/2503.17547) | ICML | lesson 05 & `absorption` pipeline: nested dictionaries against absorption | |
| [Mueller et al. (2025), MIB: A Mechanistic Interpretability Benchmark](https://arxiv.org/abs/2504.13151) (`arXiv:2504.13151`) | [hf.co/papers/2504.13151](https://huggingface.co/papers/2504.13151) | ICML | `docs/debate.yml` C16: causal variable & circuit localization benchmark | |
| [Smith et al. (2025), Negative Results for SAEs On Downstream Tasks and Deprioritising SAE Research](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9) | — | informal team update | the negative result; stage 3 | none released |
| [Arora et al. (2026), Language Model Circuits Are Sparse in the Neuron Basis](https://arxiv.org/abs/2601.22594) (`arXiv:2601.22594`) | [hf.co/papers/2601.22594](https://huggingface.co/papers/2601.22594) | preprint | `docs/debate.yml` C17: neuron-basis circuit sparsity | |
| [Cammarata (2026), Neural Networks Are Already Clean](https://already-clean.goodfire.com/) | — | informal essay, "a working hypothesis" | the counter-position; stage 4 | none released; a companion paper is announced |
| [Takes on "Already Clean", LessWrong (2026)](https://www.lesswrong.com/posts/p6kaX6LqfTHFqC6r6/takes-on-already-clean) | — | commentary | a neuron-basis researcher's reading | |
| [Are Neural Networks Already Clean?, Evidence Press (2026)](https://evidencepress.org/articles/neural-networks-already-clean/) | — | secondary audit | open question C10; no model was run | |
| [Alemi et al. (2018), Fixing a Broken ELBO](https://arxiv.org/abs/1711.00464) (`arXiv:1711.00464`) | not indexed | ICML | lesson 05: VAE Rate-Distortion frontier (bridge to SAEs) | |
| [Locatello et al. (2019), Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations](https://arxiv.org/abs/1811.12359) (`arXiv:1811.12359`) | not indexed | ICML | lesson 05: unsupervised identifiability impossibility in VAEs | |

Leads named by these sources but not yet read here (do not cite them until they are): Bricken et al. (2024), features as classifiers; Apollo Research (arXiv:2502.03407) on deception probes.

## Models, SAEs and Datasets on Hugging Face (used or staged)

Pinned revisions in `conf/base/parameters_stage1.yml` are verified live by `scripts/hf_sources.py --check`.

| Repo | Kind | Revision | Licence | Used in | Notes (from the Hub API) |
| --- | --- | --- | --- | --- | --- |
| [`EleutherAI/pythia-70m-deduped`](https://huggingface.co/EleutherAI/pythia-70m-deduped) | model | `e93a9faa` | Apache 2.0 | stage 1 pilot (run) | ungated; Layer 3 residual stream in `reference/stage1_pythia70m/` |
| [`canrager/lm_sae`](https://huggingface.co/canrager/lm_sae) | model (SAEs) | `1f4fc9d1` | see card | stage 1 pilot (run) | public SAEBench Pythia-70M sweeps (Standard ReLU, TopK, Gated, P-Anneal) |
| [`EleutherAI/pythia-160m-deduped`](https://huggingface.co/EleutherAI/pythia-160m-deduped) | model | `582159a2` | Apache 2.0 | stage 1 (run) | ungated; Layer 8 `resid_post` across 16 NLP tasks in `reference/stage1_pythia160m/` |
| [`adamkarvonen/saebench_pythia-160m-deduped_width-2pow14_date-0108`](https://huggingface.co/adamkarvonen/saebench_pythia-160m-deduped_width-2pow14_date-0108) | model (SAEs) | `e8ec978f` | see card | stage 1 (run) | 16k-width matched-L0 SAEBench suite (Standard ReLU, TopK, BatchTopK, JumpReLU, Matryoshka, Gated) |
| [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2) | model | `607a30d7` | MIT | stage 1 (run) | ungated; Layer 8 `resid_post` with OpenAI TopK 32k/128k SAEs in `reference/stage1_gpt2/` |
| [`nyu-mll/glue`](https://huggingface.co/datasets/nyu-mll/glue) | dataset | `bcdcba79` | other | stage 1 (run) | SST-2 sentiment, CoLA grammaticality, MRPC paraphrase, QNLI entailment |
| [`stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb) | dataset | `e6281661` | other | stage 1 (run) | IMDb movie reviews: bidirectional OOD sentiment shift with SST-2 |
| [`cornell-movie-review-data/rotten_tomatoes`](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes) | dataset | `aa13bc28` | other | stage 1 (run) | Rotten Tomatoes critic snippets: OOD sentiment transfer from SST-2 |
| [`fancyzhx/ag_news`](https://huggingface.co/datasets/fancyzhx/ag_news) | dataset | `eb185aad` | unknown | stage 1 (run) | 4 one-vs-rest news topic tasks (headline → article body OOD shift) |
| [`cardiffnlp/tweet_eval`](https://huggingface.co/datasets/cardiffnlp/tweet_eval) | dataset | `b3a375ba` | other | stage 1 (run) | 4 social/safety tasks: irony, hate speech, offensive language, sentiment |
| [`google/boolq`](https://huggingface.co/datasets/google/boolq) | dataset | `35b264d0` | CC BY-SA 3.0 | stage 1 (run) | reading-comprehension yes/no factual probing |
| [`fancyzhx/dbpedia_14`](https://huggingface.co/datasets/fancyzhx/dbpedia_14) | dataset | `9abd46cf` | CC BY-SA 3.0 | stage 1 (run) | encyclopedic entity-type classification |
| [`EleutherAI/pythia-160m`](https://huggingface.co/EleutherAI/pythia-160m) | model | `50f5173d` | Apache 2.0 | stage 1 | ungated; non-deduped Pythia-160M counterpart |
| [`google/gemma-2-2b`](https://huggingface.co/google/gemma-2-2b) | model | `c5ebcd40` | `gemma` | stage 1 (AWS/Colab) | gated; 2,614,341,888 parameters, float32 |
| [`google/gemma-2-9b-it`](https://huggingface.co/google/gemma-2-9b-it) | model | `11c9b309` | `gemma` | stages 2, 3 (AWS) | gated; 9,241,705,984 parameters, bfloat16 |
| [`google/gemma-scope-2b-pt-res`](https://huggingface.co/google/gemma-scope-2b-pt-res), [`google/gemma-scope-9b-pt-res`](https://huggingface.co/google/gemma-scope-9b-pt-res), [`google/gemma-scope-9b-it-res`](https://huggingface.co/google/gemma-scope-9b-it-res) | model (SAEs) | `fd571b47` / `f9b68981` / `e86af97a` | CC BY 4.0 | stages 1 to 3 | Gemma Scope residual-stream JumpReLU SAEs |
| [`adamkarvonen/saebench_gemma-2-2b_width-2pow12_date-0108`](https://huggingface.co/adamkarvonen/saebench_gemma-2-2b_width-2pow12_date-0108) | model (SAEs) | `b0028285` | see card | stage 1 | SAEBench Gemma-2-2B suite (and siblings `saebench_pythia-160m-deduped_*`) |

This repo's own models, datasets and report are published by `scripts/push_to_hub.py` under the token's namespace: `superposition-<pipeline>-<model>` (models), `superposition-results` and `superposition-toy-activations` (datasets), `superposition-portal` (Space). Every published card cites the papers' `arXiv:` IDs and `base_model` / `datasets` links so the Hub cross-lists our runs on each paper's `hf.co/papers` page alongside community models and datasets.

## Candidates on the Hub (not used yet)

Verified live from the Hugging Face Hub API on 2026-12-07; none of these has been run here yet. Each links directly to community work citing the same papers in `docs/debate.yml`.

| Resource | Kind | Licence | Why it fits | What stands in the way |
| --- | --- | --- | --- | --- |
| [`serteal/sparse-probing`](https://huggingface.co/datasets/serteal/sparse-probing) | dataset (cites `arXiv:2502.16681`) | see card | Community sparse-probing dataset directly tied to Kantamneni et al. (2025) on the Hub | Needs schema/split audit against the 113-dataset SAE-Probes harness (Stage 2) |
| [`chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40`](https://huggingface.co/chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40) | model (SAEs) | see card | Public BatchTopK Matryoshka SAEs on Gemma-2-2B (Bussmann et al. 2025, H8 at LM scale) | Needs GPU + gated `google/gemma-2-2b` (`scripts/sagemaker_stage1.sh`) |
| [`dwightware4/sae-pythia-160m-32k-3seeds`](https://huggingface.co/dwightware4/sae-pythia-160m-32k-3seeds) | model (cites `arXiv:2501.16615`) | see card | 3-seed Pythia-160M 32k SAEs directly reproducing Paulo & Belrose (2025) cross-seed stability (H9 at LM scale) | Needs loader check for `sae-lens` compatibility before running `cross_seed_mcc` |
| [`EleutherAI/sae-llama-3-8b-32x`](https://huggingface.co/EleutherAI/sae-llama-3-8b-32x) | model (SAEs) | MIT | Public 32x TopK SAEs on Llama 3 8B (the scale studied by Paulo & Belrose 2025) | 8B base model requires multi-GPU or 24GB+ VRAM (`ml.g5.xlarge` / `ml.g5.2xlarge`) |
| [`Goodfire/Llama-3.3-70B-Instruct-SAE-l50`](https://huggingface.co/Goodfire/Llama-3.3-70B-Instruct-SAE-l50) | model (SAEs) | `llama3.3` | Goodfire's own released SAE checkpoint — direct community counterpart to Goodfire's "Already Clean" essay | 70B base model compute cost |
| [`jbloom/GPT2-Small-SAEs-Reformatted`](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted) | model (SAEs) | MIT | Ungated GPT-2 Small residual SAEs (runs locally on Apple Silicon) | Needs GPT-2 Small probing arm added to `run_stage1_lm.py` |
| [`mib-bench/ioi`](https://huggingface.co/datasets/mib-bench/ioi) | dataset (cites `arXiv:2504.13151`) | MIT | Official MIB causal-localization dataset (IOI) for testing C16 (neurons vs SAEs on causal localization) | Needs causal-interchange evaluation harness (`pyvene` / `transformer-lens`) |
| [`BurnyCoder/grokking-modular-addition-transformer`](https://huggingface.co/BurnyCoder/grokking-modular-addition-transformer) | model (cites `arXiv:2301.05217`) | see card | Community modular-addition grokking checkpoint (`P=113`) to cross-check our `grok` seed variance (Lesson 04) | Needs weight-key mapping to `models/transformer.py` |

## Leaderboards

| Leaderboard | Where | Relation |
| --- | --- | --- |
| [MIB: Mechanistic Interpretability Benchmark](https://huggingface.co/spaces/mib-bench/leaderboard) | Hugging Face Space | Official interpretability leaderboard (Mueller et al. 2025, `arXiv:2504.13151`, C16): circuit localization and causal variable localization tracks |
| SAEBench | neuronpedia.org/sae-bench (per the paper's abstract) | Not a Hugging Face Space; its SAEs live on the Hub (`canrager/lm_sae`, `adamkarvonen/saebench_*`) |

None of this repo's stage-0 toy models is entered on a leaderboard.

## Communities, Interactive Tools & Python Learning Resources

Open-source ecosystems, interactive feature explorers, curricula, and community hubs around superposition, SAEs, and circuits (weighted toward code you can run and modify):

| Resource | Kind | Link | What it provides |
| --- | --- | --- | --- |
| **Hugging Face Papers** | Paper & artifact index | [huggingface.co/papers](https://huggingface.co/papers) | Community discussions, models, datasets, and Spaces citing each arXiv paper in the table above |
| **ARENA 3.0** | Hands-on curriculum | [github.com/callummcdougall/ARENA_3.0](https://github.com/callummcdougall/ARENA_3.0) | Structured exercises & notebooks covering Toy Models of Superposition, SAEs in toy models (resampling, Gated, JumpReLU), real-model SAEs, and SAE circuits |
| **SAELens** | General-purpose SAE toolkit | [github.com/jbloomAus/SAELens](https://github.com/jbloomAus/SAELens) · [docs](https://decoderesearch.github.io/SAELens/) | Training, pretrained SAE loading, SynthSAEBench synthetic-data tutorials, logit lens, and feature analysis |
| **dictionary_learning** | Hackable SAE research codebase | [github.com/saprmarks/dictionary_learning](https://github.com/saprmarks/dictionary_learning) | Reference PyTorch implementations (Standard, Gated, TopK, BatchTopK, JumpReLU, Matryoshka) + Pythia-70M pretrained dictionaries across MLP, attention, and residual sites |
| **EleutherAI/sparsify** | HF SAE & transcoder trainer | [github.com/EleutherAI/sparsify](https://github.com/EleutherAI/sparsify) | Trains k-sparse SAEs and transcoders on Hugging Face models on the fly (no disk caching) |
| **NNsight** | Interventions & tutorials | [github.com/ndif-team/nnsight](https://github.com/ndif-team/nnsight) · [tutorials](https://nnsight.net/tutorials/) | Activation capture, patching, Pythia-70M dictionary-learning Colab, SAE evaluation, and attribution graphs |
| **SAEBench** | Multi-metric SAE benchmark | [github.com/adamkarvonen/SAEBench](https://github.com/adamkarvonen/SAEBench) | Evaluates SAEs across 8 metrics (interpretability, disentanglement, unlearning, sparse probing — beyond reconstruction alone) |
| **circuit-tracer** | Transcoders & attribution graphs | [github.com/safety-research/circuit-tracer](https://github.com/safety-research/circuit-tracer) | Attribution graphs using MLP & cross-layer transcoders, feature interventions, and Gemma-2-2B circuit demos |
| **Neuronpedia** | Interactive SAE explorer | [neuronpedia.org](https://www.neuronpedia.org/) · [code](https://github.com/hijohnnylin/neuronpedia) | Interactive feature dashboards, activation search, steering, circuit exploration, and SAEBench visualisations |
| **superposition-toy-models** | Compact NumPy reference | [github.com/fatihcx/superposition-toy-models](https://github.com/fatihcx/superposition-toy-models) | Independent NumPy implementation with analytic gradients, feature dimensionality, and Gram-matrix analysis |
| **TransformerLens** | Hook-point library | [github.com/TransformerLensOrg/TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) | Standard hook-point library for open-weights transformers |
| **pyvene** | Causal abstraction library | [github.com/stanfordnlp/pyvene](https://github.com/stanfordnlp/pyvene) | Interchange interventions and causal variable localization (used by MIB) |
| **Transformer Circuits Thread** | Research journal | [transformer-circuits.pub](https://transformer-circuits.pub/) | Anthropic's primary publications on superposition, monosemanticity, and circuit tracing |
| **EleutherAI & Goodfire** | Research groups | [eleuther.ai](https://www.eleuther.ai/) · [goodfire.ai/research](https://www.goodfire.ai/research) | Open Pythia models, cross-seed SAE stability, "Already Clean" essay, and Llama-3.3-70B SAE checkpoints |

> **Practical versioning note:** Current SAELens installs TransformerLens 4, which removed `HookedTransformer` in favour of `SAETransformerBridge`. Keep separate pinned environments for older course notebooks vs current-library experiments.

### Recommended 6-Stage Code-Centric Learning Route

Implemented as [`notebooks/06_colab_hf_learning_path.ipynb`](./notebooks/06_colab_hf_learning_path.ipynb) (with one-click Google Colab GPU & Hugging Face Hub integration):

1. **Reproduce superposition** (`01_toy_models.ipynb`, ARENA 3.0, Elhage et al. 2022) — sweep sparsity/importance and plot $W^T W$ geometry.
2. **Recover known features** (`02_sparse_autoencoders.ipynb`, SAELens SynthSAEBench) — compare β-VAE, ReLU, TopK, BatchTopK, JumpReLU, and Matryoshka against ground-truth MCC and Rate-Distortion.
3. **Modify the encoder** (`05_vaes_to_modern_saes.ipynb`, `dictionary_learning`) — measure and curb hierarchical feature absorption.
4. **Inspect real activations on Colab GPU** (`06_colab_hf_learning_path.ipynb`, `scripts/colab_run.sh`, NNsight, Neuronpedia) — probe `EleutherAI/pythia-160m-deduped` (6 matched-L0 SAEBench architectures) and `openai-community/gpt2` (OpenAI TopK 32k/128k).
5. **Evaluate rigorously, not just visualise** (`03_sparse_probing.ipynb`, SAEBench, `superposition.findings`) — Holm-adjusted paired 95% intervals, Cohen's $d_z$, and task win-rates across 16 NLP tasks.
6. **Connect features to circuits & transcoders** (`circuit-tracer`, `EleutherAI/sparsify`, `pyvene`, MIB Leaderboard) — move from feature catalogues to causal attribution graphs and interventions.

## Data

Stage 0 generates its data from seeds (`toy`, `sae`, `probing`, `absorption`, `transformer`). Stage 1 uses 16 public binary NLP tasks built from pinned Hub datasets (`nyu-mll/glue`, `stanfordnlp/imdb`, `cornell-movie-review-data/rotten_tomatoes`, `fancyzhx/ag_news`, `cardiffnlp/tweet_eval`, `google/boolq`, `fancyzhx/dbpedia_14`). Later stages: the 113 probing datasets in the SAE-Probes repository; HarmBench, Alpaca (cleaned), AdvBench and over-refusal bench (stage 3; DeepMind also used an internal dataset, so that stage is COMPARABLE only); ImageNet (stage 4, licence required).
