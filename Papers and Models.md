# Papers and Models

What the work rests on, and what of it is public. Citations and quotes: [`docs/debate.yml`](./docs/debate.yml); published numbers: [`conf/base/parameters_benchmarks.yml`](./conf/base/parameters_benchmarks.yml). Everything here was read from fetched text on 2026-11-12 (Exa; Hugging Face Hub API), not from memory.

## Papers and posts

| Source | Kind | What it is used for | Code |
| --- | --- | --- | --- |
| [Elhage et al. (2022), Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/) | article | lesson 01: the ReLU output model, its read-outs | Colab linked from the article |
| [Bricken et al. (2023), Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features) | article | lesson 02: ReLU + L1 SAE | |
| [Gao et al. (2024), Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093) | preprint | lesson 02: TopK SAE | |
| [Nanda et al. (2023), Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217) | ICLR | lesson 04: transformer, Fourier features, clean neurons | [neelnanda.io/grokking-paper](https://neelnanda.io/grokking-paper) |
| [Gurnee et al. (2023), Finding Neurons in a Haystack](https://arxiv.org/abs/2305.01610) | preprint | lesson 03: k-sparse probes on neurons | |
| [Kantamneni et al. (2025), Are Sparse Autoencoders Useful? A Case Study in Sparse Probing](https://arxiv.org/abs/2502.16681) | ICML | lesson 03; stages 1 and 2 | [JoshEngels/SAE-Probes](https://github.com/JoshEngels/SAE-Probes), [sae-probes/sae-probes](https://github.com/sae-probes/sae-probes) |
| [Karvonen et al. (2025), SAEBench](https://arxiv.org/abs/2503.09532) | ICML | stage 1: eight SAE evaluations, 200+ SAEs | [adamkarvonen/SAEBench](https://github.com/adamkarvonen/SAEBench) |
| [Smith et al. (2025), Negative Results for SAEs On Downstream Tasks and Deprioritising SAE Research](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9) | informal team update | the negative result; stage 3 | none released |
| [Cammarata (2026), Neural Networks Are Already Clean](https://already-clean.goodfire.com/) | informal essay, "a working hypothesis" | the counter-position; stage 4 | none released; a companion paper is announced |
| [Takes on "Already Clean", LessWrong (2026)](https://www.lesswrong.com/posts/p6kaX6LqfTHFqC6r6/takes-on-already-clean) | commentary | a neuron-basis researcher's reading | |
| [Are Neural Networks Already Clean?, Evidence Press (2026)](https://evidencepress.org/articles/neural-networks-already-clean/) | secondary audit | open question C10; no model was run | |
| [Alemi et al. (2018), Fixing a Broken ELBO](https://arxiv.org/abs/1711.00464) | ICML | lesson 05: VAE Rate-Distortion frontier (bridge to SAEs) | |
| [Locatello et al. (2019), Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations](https://arxiv.org/abs/1811.12359) | ICML | lesson 05: unsupervised identifiability impossibility in VAEs | |
| [Rajamanoharan et al. (2024), Jumping Ahead: JumpReLU SAEs](https://arxiv.org/abs/2407.14435) | preprint | lesson 05: JumpReLU STE + direct L0 sparsity | |
| [Chanin et al. (2024), A is for Absorption](https://arxiv.org/abs/2409.14507) | preprint | lesson 05 & `absorption` pipeline: feature splitting and absorption | |
| [Ayonrinde et al. (2024), Interpretability as Compression (MDL-SAEs)](https://arxiv.org/abs/2410.11179) | preprint | lesson 05: MDL / compression framing of SAEs | |
| [Bussmann et al. (2024), BatchTopK Sparse Autoencoders](https://arxiv.org/abs/2412.06410) | preprint | lesson 05: BatchTopK adaptive per-sample L0 | [bartbussmann/BatchTopK](https://github.com/bartbussmann/BatchTopK) |
| [Paulo & Belrose (2025), SAEs Trained on the Same Data Learn Different Features](https://arxiv.org/abs/2501.16615) | preprint | lesson 05: cross-seed dictionary stability (C15, H9) | |
| [Leask et al. (2025), SAEs Do Not Find Canonical Units of Analysis](https://arxiv.org/abs/2502.04878) | ICLR | lesson 05: SAE stitching & meta-SAEs (Identifiability) | |
| [Bussmann et al. (2025), Matryoshka Sparse Autoencoders](https://arxiv.org/abs/2503.17547) | ICML | lesson 05 & `absorption` pipeline: nested dictionaries against absorption | |
| [Mueller et al. (2025), MIB: A Mechanistic Interpretability Benchmark](https://arxiv.org/abs/2504.13151) | ICML | `docs/debate.yml` C16: causal variable & circuit localization benchmark | |
| [Arora et al. (2026), Language Model Circuits Are Sparse in the Neuron Basis](https://arxiv.org/abs/2601.22594) | preprint | `docs/debate.yml` C17: neuron-basis circuit sparsity | |

Leads named by these sources but not yet read here (do not cite them until they are): Bricken et al. (2024), features as classifiers; Apollo Research (arXiv:2502.03407) on deception probes.

## Models and SAEs on Hugging Face

| Id | Used in | Notes (from the Hub API) |
| --- | --- | --- |
| [`google/gemma-2-2b`](https://huggingface.co/google/gemma-2-2b) | stage 1 | gated; 2,614,341,888 parameters, float32 |
| [`google/gemma-2-9b-it`](https://huggingface.co/google/gemma-2-9b-it) | stages 2, 3 | gated; 9,241,705,984 parameters, bfloat16 |
| [`google/gemma-scope-2b-pt-res`](https://huggingface.co/google/gemma-scope-2b-pt-res), [`google/gemma-scope-9b-pt-res`](https://huggingface.co/google/gemma-scope-9b-pt-res), [`google/gemma-scope-9b-it-res`](https://huggingface.co/google/gemma-scope-9b-it-res) | stages 1 to 3 | Gemma Scope residual-stream SAEs |
| `adamkarvonen/saebench_gemma-2-2b_width-2pow12_date-0108` and siblings (`saebench_pythia-160m-deduped_*`) | stage 1 | the SAEBench SAE suite |
| [`EleutherAI/pythia-160m`](https://huggingface.co/EleutherAI/pythia-160m) | stage 1 | ungated |

This repo's own models, datasets and report are published by `scripts/push_to_hub.py` under the token's namespace: `superposition-<pipeline>-<model>` (models), `superposition-results` and `superposition-toy-activations` (datasets), `superposition-portal` (Space).

## Leaderboards

| Leaderboard | Where | Relation |
| --- | --- | --- |
| [MIB: Mechanistic Interpretability Benchmark](https://huggingface.co/spaces/mib-bench/leaderboard) | Hugging Face Space | the one interpretability leaderboard found on the Hub; its tracks and methods have not been read here yet (a `/form-hypothesis` lead) |
| SAEBench | neuronpedia.org/sae-bench (per the paper's abstract) | not on Hugging Face; its SAEs are |

None of this repo's models is entered on a leaderboard: the stage-0 models are toy-scale.

## Data

Stage 0 generates its data from seeds. Later stages: the 113 probing datasets in the SAE-Probes repository; HarmBench, Alpaca (cleaned), AdvBench and over-refusal bench (stage 3; the DeepMind post also used an internal dataset, which is why that stage is COMPARABLE only); ImageNet (stage 4, licence required).
