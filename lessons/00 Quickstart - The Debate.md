---
marp: true
theme: default
paginate: true
math: katex
title: "00 · Quickstart: the debate"
style: |
  details { border: 1px solid rgba(140,149,159,.45); border-radius: 8px; padding: .25em .8em; margin: .35em 0; font-size: .72em; }
  summary { cursor: pointer; font-size: 1.15em; }
  details[open] { background: rgba(140,149,159,.08); }
  section:has(details[open]) details:not([open]) { display: none; }
  section.theory { font-size: 23px; }
  section.theory p { margin: .45em 0; }
  table { font-size: .68em; }
---

<!-- _class: lead -->
# 00 · Quickstart: the debate
### Is superposition why neurons are hard to read, and are sparse autoencoders the way through?

`kedro run --env smoke` · notebook `notebooks/00_quickstart.ipynb` · report version: `docs/index.html`

**Reproduces:** Elhage et al. (2022) [[1](https://transformer-circuits.pub/2022/toy_model/)] and Nanda et al. (2023) [[2](https://arxiv.org/abs/2301.05217)]; maps Kantamneni et al. (2025) [[3](https://arxiv.org/abs/2502.16681)], Smith et al. (2025) [[4](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9)] and Cammarata (2026) [[5](https://already-clean.goodfire.com/)]

---

<!-- _class: theory -->

## Theory

**Model: a sparse autoencoder (SAE) of a network's activations** [[6](https://transformer-circuits.pub/2023/monosemantic-features)]

```math
f = \mathrm{ReLU}(W_e (h - b_d) + b_e), \qquad \hat h = D f + b_d
```

where $h$ = the network's activations at one layer; $f$ = the SAE's latents, most of them zero; $D$ = the dictionary, one unit-norm direction per latent; $W_e, b_e, b_d$ = encoder weights and biases; $\hat h$ = the reconstruction

- **The hypothesis behind it (superposition)** [[1](https://transformer-circuits.pub/2022/toy_model/)]: a network stores more features than it has neurons, so neurons mix features and a dictionary is needed to separate them
- **Two challenges:** SAE latents lose to simple probes downstream [3][[4](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9)]; and the neurons may already be readable [[5](https://already-clean.goodfire.com/)]

---

## Core ideas

_Click a panel to open it; work through them in order._

<details>
<summary><b>① One word, two meanings</b></summary>

**Superposition as a count** [[1](https://transformer-circuits.pub/2022/toy_model/)]: $n$ features in $m < n$ dimensions, each with fractional dimensionality.

**Superposition as a learning principle** [[5](https://already-clean.goodfire.com/)]: unrelated things share a neuron because they rarely interfere.

The essay [[5](https://already-clean.goodfire.com/)] grants the first and disputes the second. A toy model with independent features cannot tell them apart (lesson 01, hypothesis H3).

</details>

<details>
<summary><b>② What "useful" is measured against</b></summary>

Kantamneni et al. [[3](https://arxiv.org/abs/2502.16681)] and DeepMind [[4](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9)] measure prediction against a supervised baseline (a dense linear probe). The essay [[5](https://already-clean.goodfire.com/)] measures understanding against the neuron basis. An SAE can lose one test and win the other.

</details>

<details>
<summary><b>③ The two pieces do not simply oppose each other</b></summary>

Both doubt that SAEs are the route to understanding. DeepMind [[4](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9)]: SAEs lose to baselines, so deprioritise them. Goodfire [[5](https://already-clean.goodfire.com/)]: networks need no untangling, so read the neurons. They differ on why and on what to do next.

</details>

<details>
<summary><b>④ Every claim has a status</b></summary>

`established` = a published measurement; `interpretation` = an author's conclusion; `open` = not yet measured. The claims, with quotes and sources, are in `docs/debate.yml`.

</details>

<details>
<summary><b>⑤ Check before you build: reconciliation</b></summary>

Each model reproduces a named paper's number at the reference setup and reports PASS or FAIL (`conf/base/parameters_benchmarks.yml`). A tolerance is never loosened to make a run pass.

</details>

<details>
<summary><b>⑥ Is a gap real?</b></summary>

**Paired gap between two methods** (`findings.py`)

$\displaystyle \bar d = \frac{1}{n}\sum_{u=1}^{n} (\ell^{A}_ {u} - \ell^{B}_ {u}), \qquad \bar d \pm t_{0.975,\thinspace n-1}\thinspace \frac{s_d}{\sqrt n}$

where $\ell_u$ = a method's loss on unit $u$ (a true feature, a probing task); $s_d$ = the sd of the differences; $n$ = the number of units. A gap is called real only if its Holm-adjusted p-value is below 0.05.

</details>

<details>
<summary><b>⑦ From question to hypothesis</b></summary>

A hypothesis names the claims it tests and the experiment that would move them (`docs/debate.yml`, `/form-hypothesis`). Stage 0 runs here on an Apple GPU; stages 1 to 4 are planned for AWS and have not been run.

</details>

---

## Results: what reproduces here

| Lesson | Model | Paper, where | Published | This repo | Status |
| --- | --- | --- | --- | --- | --- |
| 01 | linear toy model | [[1](https://transformer-circuits.pub/2022/toy_model/)], Basic Results | 5 features | <!--r:linear.n_represented-->5.0<!--/r--> | <!--r:linear.status-->PASS<!--/r--> |
| 01 | ReLU toy model, dense | [[1](https://transformer-circuits.pub/2022/toy_model/)], Basic Results | 5 features | <!--r:dense.n_represented-->5.0<!--/r--> | <!--r:dense.status-->PASS<!--/r--> |
| 04 | transformer, test accuracy | [[2](https://arxiv.org/abs/2301.05217)], Section 3 | near 100% | <!--r:grok.test_accuracy-->100.0%<!--/r--> | <!--r:grok.status-->PASS<!--/r--> |
| 04 | transformer, clean neurons | [[2](https://arxiv.org/abs/2301.05217)], Section 4.2 | 84.6% | <!--r:grok.clean_neuron_share-->73.0%<!--/r--> | <!--r:grok.status-->PASS<!--/r--> |

<!--r:count.PASS-->4<!--/r--> benchmarked metrics pass, <!--r:count.FAIL-->0<!--/r--> fail. Reference run: version <!--r:env.version-->0.1.0<!--/r-->, commit <!--r:env.commit-->7d031d2<!--/r-->, <!--r:env.frozen-->2026-12-06<!--/r-->, device <!--r:env.device-->cpu (transformer), cpu (toy models, SAEs)<!--/r-->; data generated by the pipelines from their seeds.

---

## Questions to take further

| | Question | Where |
| --- | --- | --- |
| H1 | Do sparse probes on SAE latents transfer better under shift? | lesson 03 |
| H2 | Narrow a layer: coarser units, or mixtures? | lesson 04 |
| H3 | Related features: superposed or merged? | lesson 01 |
| H4 | Do neuron probes close the gap SAE probes leave? | stage 2 (AWS) |
| H5 | Does DeepMind's result hold on public data only? | stage 3 (AWS) |
| H6 | Neurons or SAE latents: which are the cleaner units? | lesson 04 |
| H7 | Gaussian beta-VAE vs sparse SAEs on Rate-Distortion and MCC | lesson 05 |
| H8 | Do standard SAEs absorb hierarchical parents while Matryoshka preserves them? | lesson 05 |
| H9 | Do TopK/BatchTopK lose cross-seed stability vs ReLU+L1? | lesson 05 |

_Want to drill these actively? This repo vendors Jane Street's `socratic-tutor` skill (`.claude/skills/socratic-tutor/`): ask your agent to "quiz me on lessons 00–05"._

---

## Learn more

1. Elhage, N. et al. (2022). Toy Models of Superposition. *Transformer Circuits Thread*. [transformer-circuits.pub/2022/toy_model](https://transformer-circuits.pub/2022/toy_model/)
2. Nanda, N., Chan, L., Lieberum, T., Smith, J. & Steinhardt, J. (2023). Progress measures for grokking via mechanistic interpretability. *ICLR*. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
3. Kantamneni, S., Engels, J., Rajamanoharan, S., Tegmark, M. & Nanda, N. (2025). Are Sparse Autoencoders Useful? A Case Study in Sparse Probing. *ICML, PMLR 267*. [arXiv:2502.16681](https://arxiv.org/abs/2502.16681)
4. Smith, L., Rajamanoharan, S., Conmy, A., McDougall, C., Kramar, J., Lieberum, T., Shah, R. & Nanda, N. (2025). Negative Results for SAEs On Downstream Tasks and Deprioritising SAE Research. *DeepMind Safety Research*. [post](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9)
5. Cammarata, N. (2026). Neural Networks Are Already Clean. *Goodfire* (informal essay). [already-clean.goodfire.com](https://already-clean.goodfire.com/)
6. Bricken, T. et al. (2023). Towards Monosemanticity: Decomposing Language Models With Dictionary Learning. *Transformer Circuits Thread*. [transformer-circuits.pub/2023/monosemantic-features](https://transformer-circuits.pub/2023/monosemantic-features)

_Last reviewed: 2026-11-12_
