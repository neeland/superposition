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

**Model: sparse autoencoder, ReLU with L1 penalty** [1]

```math
f = \mathrm{ReLU}(W_e (h - b_d) + b_e), \qquad \hat h = D f + b_d, \qquad L = \lVert h - \hat h \rVert^2 + \lambda \lVert f \rVert_1
```

where $h$ = hidden activations of the `sparse` toy model (lesson 01); $f$ = latents; $D$ = dictionary with unit-norm columns; $W_e, b_e, b_d$ = encoder weights and biases; $\lambda$ = the sparsity penalty

- **TopK** [2]: keep the $k$ largest pre-activations instead of penalising; the loss is the reconstruction error alone
- **Neurons** [3]: no training; the dictionary is the network's own basis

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

`relu`: 40 latents, $\lambda$ = 0.02, decoder columns renormalised after every step so the penalty cannot be dodged by shrinking $f$ [1].

</details>

<details>
<summary><b>③ TopK</b></summary>

`topk`: 40 latents, $k$ = 2 active per input [2]. Sparsity is set directly, so there is no penalty to tune.

</details>

<details>
<summary><b>④ The neuron basis as a dictionary</b></summary>

`neurons`: $D = I$, $f = h$. Reconstruction is perfect and every unit is always active; the question is only whether the five hidden units line up with true features [3].

</details>

<details>
<summary><b>⑤ How it is fitted here</b></summary>

50,000 activations (last 20% held out), Adam, learning rate 0.001, batches of 1,024, 10,000 steps, ⟪topk.n_runs⟫ seeds. No dead-latent resampling [1] and no auxiliary loss [2]: `dead_fraction` is reported instead.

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
| neurons [3] | ⟪neurons.mcc⟫ | ⟪neurons.explained_variance⟫ | ⟪neurons.l0⟫ | ⟪neurons.dead_fraction⟫ |
| ReLU + L1 [1] | ⟪relu.mcc⟫ | ⟪relu.explained_variance⟫ | ⟪relu.l0⟫ | ⟪relu.dead_fraction⟫ |
| TopK [2] | ⟪topk.mcc⟫ | ⟪topk.explained_variance⟫ | ⟪topk.l0⟫ | ⟪topk.dead_fraction⟫ |

![w:480](figures/02-recovery.png) ![w:440](figures/02-gaps.png)

---

## Questions to take further

- This toy model is superposed by construction, so a dictionary should win. What would the same table look like on a network whose neurons are already single-feature (lesson 04, **H6**)?
- How do MCC and dead latents move with the number of latents, $k$ and $\lambda$?
- Feature absorption and missing concepts are reported for SAEs on language models [4]: can either be produced here with correlated features?

---

## Learn more

1. Bricken, T. et al. (2023). Towards Monosemanticity: Decomposing Language Models With Dictionary Learning. *Transformer Circuits Thread*. [transformer-circuits.pub/2023/monosemantic-features](https://transformer-circuits.pub/2023/monosemantic-features)
2. Gao, L. et al. (2024). Scaling and evaluating sparse autoencoders. [arXiv:2406.04093](https://arxiv.org/abs/2406.04093)
3. Cammarata, N. (2026). Neural Networks Are Already Clean. *Goodfire* (informal essay). [already-clean.goodfire.com](https://already-clean.goodfire.com/)
4. Karvonen, A. et al. (2025). SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability. *ICML, PMLR 267*. [arXiv:2503.09532](https://arxiv.org/abs/2503.09532)

_Last reviewed: 2026-11-12_
