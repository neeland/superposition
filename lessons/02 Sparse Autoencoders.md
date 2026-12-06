---
marp: true
theme: default
paginate: true
math: katex
title: "02 · Sparse autoencoders"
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
# 02 · Sparse autoencoders
### Can a dictionary recover the features a network superposed? And what does the neuron basis recover?

`kedro run --pipeline sae` · notebook `notebooks/02_sparse_autoencoders.ipynb`

**Reproduces:** no published number on this setup. Compared, not reconciled: the dictionaries are scored against the toy model's true features

---

<!-- _class: theory -->

## Theory

**Model: sparse autoencoder, ReLU with L1 penalty** [[1](https://transformer-circuits.pub/2023/monosemantic-features)]

```math
f = \mathrm{ReLU}(W_e (h - b_d) + b_e), \qquad \hat h = D f + b_d, \qquad L = \lVert h - \hat h \rVert^2 + \lambda \lVert f \rVert_1
```

where $h$ = hidden activations of the `sparse` toy model (lesson 01); $f$ = latents; $D$ = dictionary with unit-norm columns; $W_e, b_e, b_d$ = encoder weights and biases; $\lambda$ = the sparsity penalty

- **TopK** [[2](https://arxiv.org/abs/2406.04093)]: keep the $k$ largest pre-activations instead of penalising; the loss is the reconstruction error alone
- **Neurons** [[3](https://already-clean.goodfire.com/)]: no training; the dictionary is the network's own basis

---

## Core ideas

_Click a panel to open it; work through them in order._

<details>
<summary><b>① Ground truth, visible</b></summary>

**Mean max cosine (MCC)**

$\displaystyle \mathrm{MCC} = \frac{1}{|R|} \sum_{i \in R} \max_j \thinspace \lvert \cos(W_i, D_j) \rvert$

where $W_i$ = the true direction of feature $i$; $D_j$ = dictionary direction $j$; $R$ = the features the toy model represents. One = every true feature has its own dictionary direction. No language model offers this check.

</details>

<details>
<summary><b>② ReLU with L1</b></summary>

`relu`: 40 latents, $\lambda$ = 0.02, decoder columns renormalised after every step so the penalty cannot be dodged by shrinking $f$ [[1](https://transformer-circuits.pub/2023/monosemantic-features)].

</details>

<details>
<summary><b>③ TopK</b></summary>

`topk`: 40 latents, $k$ = 2 active per input [[2](https://arxiv.org/abs/2406.04093)]. Sparsity is set directly, so there is no penalty to tune.

</details>

<details>
<summary><b>④ The neuron basis as a dictionary</b></summary>

`neurons`: $D = I$, $f = h$. Reconstruction is perfect and every unit is always active; the question is only whether the five hidden units line up with true features [[3](https://already-clean.goodfire.com/)].

</details>

<details>
<summary><b>⑤ How it is fitted here</b></summary>

50,000 activations (last 20% held out), Adam, learning rate 0.001, batches of 1,024, 10,000 steps, <!--r:topk.n_runs-->5<!--/r--> seeds. No dead-latent resampling [[1](https://transformer-circuits.pub/2023/monosemantic-features)] and no auxiliary loss [[2](https://arxiv.org/abs/2406.04093)]: `dead_fraction` is reported instead.

</details>

<details>
<summary><b>⑥ Reading a gap</b></summary>

The gaps are paired over true features (loss = 1 − max cosine, first seed) with a 95% interval; the verdict is Holm-adjusted (lesson 00, ⑥).

</details>

---

## In code

```python
def encode(self, h):
    pre = self.enc(h - self.b_d)
    if self.kind == "topk":                       # keep the k largest
        top = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, top.indices, torch.relu(top.values))
    return torch.relu(pre)                        # ReLU + L1 in the loss
```

Config: `conf/base/parameters_sae.yml` → `sae.models.<name>`

---

## Results: compared, not reconciled

| Dictionary | MCC | Explained variance | Active latents (L0) | Dead latents |
| --- | --- | --- | --- | --- |
| neurons [[3](https://already-clean.goodfire.com/)] | <!--r:neurons.mcc-->0.718<!--/r--> | <!--r:neurons.explained_variance-->1.000<!--/r--> | <!--r:neurons.l0-->3.5<!--/r--> | <!--r:neurons.dead_fraction-->0.0%<!--/r--> |
| ReLU + L1 [[1](https://transformer-circuits.pub/2023/monosemantic-features)] | <!--r:relu.mcc-->0.998<!--/r--> | <!--r:relu.explained_variance-->1.000<!--/r--> | <!--r:relu.l0-->1.4<!--/r--> | <!--r:relu.dead_fraction-->37.0%<!--/r--> |
| TopK [[2](https://arxiv.org/abs/2406.04093)] | <!--r:topk.mcc-->1.000<!--/r--> | <!--r:topk.explained_variance-->0.985<!--/r--> | <!--r:topk.l0-->2.0<!--/r--> | <!--r:topk.dead_fraction-->69.0%<!--/r--> |

![w:480](figures/02-recovery.png) ![w:440](figures/02-gaps.png)

---

## Questions to take further

- This toy model is superposed by construction, so a dictionary should win. What would the same table look like on a network whose neurons are already single-feature (lesson 04, **H6**)?
- How do MCC and dead latents move with the number of latents, $k$ and $\lambda$?
- Feature absorption and missing concepts are reported for SAEs on language models [[4](https://arxiv.org/abs/2503.09532)]: can either be produced here with correlated features?

---

## Learn more

1. Bricken, T. et al. (2023). Towards Monosemanticity: Decomposing Language Models With Dictionary Learning. *Transformer Circuits Thread*. [transformer-circuits.pub/2023/monosemantic-features](https://transformer-circuits.pub/2023/monosemantic-features)
2. Gao, L. et al. (2024). Scaling and evaluating sparse autoencoders. [arXiv:2406.04093](https://arxiv.org/abs/2406.04093)
3. Cammarata, N. (2026). Neural Networks Are Already Clean. *Goodfire* (informal essay). [already-clean.goodfire.com](https://already-clean.goodfire.com/)
4. Karvonen, A. et al. (2025). SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability. *ICML, PMLR 267*. [arXiv:2503.09532](https://arxiv.org/abs/2503.09532)

_Last reviewed: 2026-11-12_
