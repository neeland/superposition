---
marp: true
theme: default
paginate: true
math: katex
title: "04 · Transformer mechanics"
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
# 04 · Transformer mechanics
### A vanilla transformer whose algorithm is known: are its neurons already clean?

`kedro run --pipeline transformer` · notebook `notebooks/04_transformer_mechanics.ipynb`

**Reproduces:** Nanda et al. (2023) [[1](https://arxiv.org/abs/2301.05217)], Section 3 (grokking, Figure 2) and Section 4.2 (single-frequency neurons, Figure 5)

---

<!-- _class: theory -->

## Theory

**Model: one-layer transformer on modular addition** [[1](https://arxiv.org/abs/2301.05217)]

```math
x_0 = E_{t} + P, \qquad x_1 = x_0 + \mathrm{Attn}(x_0), \qquad n = \mathrm{ReLU}(W_{in} x_1 + b_{in}), \qquad \mathrm{logits} = W_U (x_1 + W_{out} n + b_{out})
```

where $t$ = the tokens "a b ="; $E$ = token embedding, $P$ = learned positional embedding; $\mathrm{Attn}$ = 4 attention heads; $n$ = 512 MLP neurons, read at the "=" position; $W_U$ = unembedding to the $113$ possible answers $(a + b) \bmod 113$

- **Grokking:** the network first memorises the training pairs, then generalises thousands of epochs later
- **Known mechanism:** it computes $\cos(w_k(a+b))$ and $\sin(w_k(a+b))$ for a few key frequencies $w_k = 2\pi k / 113$

---

## Core ideas

_Click a panel to open it; work through them in order._

<details>
<summary><b>① The residual stream</b></summary>

Every block adds to the same vector $x$: the embedding writes, attention moves information between positions, the MLP computes, the unembedding reads. No LayerNorm and untied embeddings, as in the paper [[1](https://arxiv.org/abs/2301.05217)].

</details>

<details>
<summary><b>② The setup</b></summary>

$P = 113$, $d = 128$, 4 heads of dimension 32, 512 MLP neurons; 30% of the $113^2$ pairs for training; full-batch AdamW, learning rate 0.001, weight decay 1, 40,000 epochs; <!--r:grok.n_runs-->3<!--/r--> seeds [[1](https://arxiv.org/abs/2301.05217)]. Ours: float32 on Apple MPS, PyTorch's default Adam betas.

</details>

<details>
<summary><b>③ Fourier features</b></summary>

**Norm of the embedding's Fourier components** [[1](https://arxiv.org/abs/2301.05217)]

$\displaystyle \lVert F_k W_E \rVert, \quad F_k = \text{the cosine and sine of frequency } k \text{ over the inputs } 0..112$

where $W_E$ = the embedding matrix. A few tall bars = the key frequencies the network works in (Figure 3 of [[1](https://arxiv.org/abs/2301.05217)]).

</details>

<details>
<summary><b>④ Is a neuron clean?</b></summary>

**Single-frequency variance explained** [[1](https://arxiv.org/abs/2301.05217)]

$\displaystyle \mathrm{FVE}_ n = \max_k \Big(1 - \frac{\lVert a_n - \hat a_n^{(k)} \rVert^2}{\lVert a_n - \bar a_n \rVert^2}\Big)$

where $a_n$ = neuron $n$'s activation over all $(a, b)$; $\hat a_n^{(k)}$ = its best fit by a degree-2 polynomial of $\cos(w_k a), \sin(w_k a), \cos(w_k b), \sin(w_k b)$. Clean = above 85%. The paper reports 433 of 512 neurons (84.6%).

</details>

<details>
<summary><b>⑤ The same score for SAE latents</b></summary>

A TopK SAE (256 latents, $k$ = 8) is trained on the 512 neurons' activations and its live latents get the same score (`clean_latent_share`). If the neurons are already clean, what does the dictionary add? [[2](https://already-clean.goodfire.com/)]

</details>

<details>
<summary><b>⑥ No weight decay</b></summary>

`no_decay` sets weight decay to 0: the paper finds "grokking does not occur without regularization" (Section 5.3) [[1](https://arxiv.org/abs/2301.05217)].

</details>

---

## In code

```python
def forward(self, tokens):
    x = self.embed(tokens) + self.pos                          # write
    q, k, v = (...)                                            # 4 heads
    x = x + self.out(attention(q, k, v))                       # move
    neurons = torch.relu(self.mlp_in(x[:, -1]))                # compute, at "="
    return self.unembed(x[:, -1] + self.mlp_out(neurons)), neurons   # read
```

Config: `conf/base/parameters_transformer.yml` → `transformer.models.<name>`

---

## Results: reconciled to Nanda et al. (2023) [[1](https://arxiv.org/abs/2301.05217)]

| Model | Metric | Paper, where | Published | This repo (mean, sd over seeds) | Status |
| --- | --- | --- | --- | --- | --- |
| grok | test accuracy | Section 3, Figure 2 | near 100% | <!--r:grok.test_accuracy-->100.0%<!--/r--> (<!--r:grok.test_accuracy_sd-->0.0%<!--/r-->) | <!--r:grok.status-->PASS<!--/r--> |
| grok | clean neurons | Section 4.2, Figure 5 | 84.6% (one run) | <!--r:grok.clean_neuron_share-->73.0%<!--/r--> (<!--r:grok.clean_neuron_share_sd-->22.3%<!--/r-->) | <!--r:grok.status-->PASS<!--/r--> |
| no_decay | test accuracy | Section 5.3 | no grokking | <!--r:no_decay.test_accuracy-->26.7%<!--/r--> | <!--r:no_decay.status-->not reconciled<!--/r--> |
| squeeze_64 ($d_{\text{mlp}}=64$, H2) | test acc / clean neurons | [[2](https://already-clean.goodfire.com/)] analogue | coarser vs mixed | <!--r:squeeze_64.test_accuracy-->29.3%<!--/r--> / <!--r:squeeze_64.clean_neuron_share-->1.0%<!--/r--> | <!--r:squeeze_64.status-->not reconciled<!--/r--> |
| squeeze_16 ($d_{\text{mlp}}=16$, H2) | test acc / clean neurons | [[2](https://already-clean.goodfire.com/)] analogue | coarser vs mixed | <!--r:squeeze_16.test_accuracy-->28.7%<!--/r--> / <!--r:squeeze_16.clean_neuron_share-->0.0%<!--/r--> | <!--r:squeeze_16.status-->not reconciled<!--/r--> |

![w:440](figures/04-grokking.png) ![w:440](figures/04-clean-neurons.png)

---

## Diagnostics

![w:440](figures/04-spectrum.png) ![w:440](figures/04-units.png)

`grok` ($d_{\text{mlp}}=512$): clean neurons <!--r:grok.clean_neuron_share-->73.0%<!--/r--> vs clean SAE latents <!--r:grok.clean_latent_share-->21.6%<!--/r--> (SAE EV <!--r:grok.sae_explained_variance-->0.982<!--/r-->); frequencies <!--r:grok.n_frequencies-->3.3<!--/r-->; grok epoch <!--r:grok.grok_epoch-->18,466<!--/r-->. **H2 squeeze:** `squeeze_64` clean neurons <!--r:squeeze_64.clean_neuron_share-->1.0%<!--/r--> (SAE latents <!--r:squeeze_64.clean_latent_share-->0.1%<!--/r-->, frequencies <!--r:squeeze_64.n_frequencies-->0.3<!--/r-->); `squeeze_16` clean neurons <!--r:squeeze_16.clean_neuron_share-->0.0%<!--/r--> (SAE latents <!--r:squeeze_16.clean_latent_share-->0.0%<!--/r-->, frequencies <!--r:squeeze_16.n_frequencies-->0.0<!--/r-->).

**Read with care.** The three seeds have 51%, 95% and 73% clean neurons, so the 2-sd tolerance is wide and this PASS is weak. They grok at epochs 18,000, 21,800 and 15,600, later than the paper's "around 10,000". The SAE keeps only 52 to 63 of its 256 latents alive: the comparison is with an untuned dictionary.

---

## Questions to take further

- **H6:** neurons or SAE latents, which are cleaner here? Does it depend on the dictionary size and $k$?
- **H2:** narrow the MLP (512 → 64 → 16). Do neurons stay single-frequency but cover more, or mix frequencies? [[2](https://already-clean.goodfire.com/)]
- Why do the seeds differ so much in clean neurons, and why is grokking later here than in the paper (float32, Adam betas, initialisation)?
- The memorising networks (`no_decay`) have no clean neurons at all: when during training do they appear in `grok`?

---

## Learn more

1. Nanda, N., Chan, L., Lieberum, T., Smith, J. & Steinhardt, J. (2023). Progress measures for grokking via mechanistic interpretability. *ICLR*. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
2. Cammarata, N. (2026). Neural Networks Are Already Clean. *Goodfire* (informal essay). [already-clean.goodfire.com](https://already-clean.goodfire.com/)

_Last reviewed: 2026-11-12_
