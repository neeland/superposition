---
marp: true
theme: default
paginate: true
math: katex
title: "03 · Sparse probing"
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
# 03 · Sparse probing
### Are SAE latents useful downstream? Dense probes against sparse probes, in distribution and under shift

`kedro run --pipeline probing` · notebook `notebooks/03_sparse_probing.ipynb`

**Reproduces:** a toy-scale analogue of Kantamneni et al. (2025) [[1](https://arxiv.org/abs/2502.16681)] and Smith et al. (2025) [[2](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9)]. Their language-model numbers are recorded, not yet reconciled (stages 1 to 3)

---

<!-- _class: theory -->

## Theory

**Model: k-sparse probe on dictionary latents** [1][[2](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9)]

```math
S_k = \operatorname{top-}k_j \thinspace \lvert \bar f_j^{(1)} - \bar f_j^{(0)} \rvert, \qquad P(y = 1 \mid f) = \sigma\Big(\sum_{j \in S_k} \beta_j f_j + \beta_0\Big)
```

where $f$ = the latents of a dictionary (an SAE, or the neurons); $\bar f_j^{(c)}$ = the mean of latent $j$ over training examples of class $c$; $S_k$ = the $k$ latents that differ most between the classes; $\beta$ = logistic-regression coefficients; $y$ = the concept's label

- **Dense probe:** logistic regression on the whole activation vector, the baseline
- **The hope tested:** a probe on a few interpretable latents should generalise better out of distribution

---

## Core ideas

_Click a panel to open it; work through them in order._

<details>
<summary><b>① What was found on language models</b></summary>

113 datasets, Gemma-2-9B: "SAEs are chosen as the 'arrow' for 14/113 tasks, however, we see a slight decrease in performance when they are added to the quiver" [[1](https://arxiv.org/abs/2502.16681)], Section 3.1. Harmful intent, out of distribution: a dense probe scores AUROC 0.999; k-sparse SAE probes fit in distribution and transfer worse [[2](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9)].

</details>

<details>
<summary><b>② The task here</b></summary>

One task per true feature $j$ of the `sparse` toy model: is it active? Activations are the five hidden units. Labels are exact, which no language-model benchmark has. The toy model does not represent every feature (lesson 01): those tasks sit near AUROC 0.5 for every probe and pull the means down.

</details>

<details>
<summary><b>③ The shift</b></summary>

Train and test at $1 - S = 0.1$; the shifted set at $1 - S = 0.3$: features collide three times as often (`probing.data.p_active_ood`).

</details>

<details>
<summary><b>④ The four probes</b></summary>

`dense_probe`: all five hidden units. `neuron_k1`: the single best hidden unit [[3](https://arxiv.org/abs/2305.01610)]. `sae_k1`, `sae_k5`: the best 1 or 5 TopK-SAE latents. Selection uses training data only.

</details>

<details>
<summary><b>⑤ Is a gap real?</b></summary>

Loss = 1 − AUROC on the shifted set, paired over the <!--r:dense_probe.n_tasks-->20<!--/r--> tasks, 95% interval, Holm-adjusted verdict (lesson 00, ⑥).

</details>

<details>
<summary><b>⑥ What transfers to the real debate, and what does not</b></summary>

Here the SAE is close to the truth by construction (lesson 02). On a language model it is not known to be, and that is the point in dispute [[2](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9)]. A toy win for SAE probes says the method works when the dictionary is right; it says nothing about Gemma Scope.

</details>

---

## In code

```python
def probe_task(train, tests, k):
    z, y = train
    cols = np.arange(z.shape[1]) if k is None else top_k_by_mean_difference(z, y, k)
    clf = LogisticRegression(max_iter=1000).fit(z[:, cols], y)
    return {name: roc_auc_score(yt, clf.decision_function(zt[:, cols])) for name, (zt, yt) in tests.items()}
```

Config: `conf/base/parameters_probing.yml` → `probing.models.<name>`

---

## Results: compared, not reconciled

| Probe | AUROC in distribution | AUROC shifted |
| --- | --- | --- |
| dense, 5 hidden units | <!--r:dense_probe.auroc_test-->0.703<!--/r--> | <!--r:dense_probe.auroc_ood-->0.676<!--/r--> |
| best single neuron [[3](https://arxiv.org/abs/2305.01610)] | <!--r:neuron_k1.auroc_test-->0.662<!--/r--> | <!--r:neuron_k1.auroc_ood-->0.621<!--/r--> |
| best single neuron pole (H4, both poles) | <!--r:neuron_poles_k1.auroc_test-->0.655<!--/r--> | <!--r:neuron_poles_k1.auroc_ood-->0.618<!--/r--> |
| best single beta-VAE latent (H7) | <!--r:beta_vae_k1.auroc_test-->0.674<!--/r--> | <!--r:beta_vae_k1.auroc_ood-->0.635<!--/r--> |
| best single TopK SAE latent | <!--r:sae_k1.auroc_test-->0.693<!--/r--> | <!--r:sae_k1.auroc_ood-->0.639<!--/r--> |
| best 5 TopK SAE latents | <!--r:sae_k5.auroc_test-->0.712<!--/r--> | <!--r:sae_k5.auroc_ood-->0.649<!--/r--> |
| best single BatchTopK latent | <!--r:batch_topk_k1.auroc_test-->0.699<!--/r--> | <!--r:batch_topk_k1.auroc_ood-->0.675<!--/r--> |
| best single JumpReLU latent | <!--r:jumprelu_k1.auroc_test-->0.679<!--/r--> | <!--r:jumprelu_k1.auroc_ood-->0.648<!--/r--> |
| best single Matryoshka latent | <!--r:matryoshka_k1.auroc_test-->0.664<!--/r--> | <!--r:matryoshka_k1.auroc_ood-->0.606<!--/r--> |

![w:470](figures/03-auroc.png) ![w:450](figures/03-gaps.png)

Published, for stage 2 and 3: dense probe AUROC 1.0 / 1.0 / 0.999 (train / validation / OOD) [[2](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9)]; SAE probes chosen for 14 of 113 tasks [[1](https://arxiv.org/abs/2502.16681)].

---

## Questions to take further

- **H1:** which gaps above are real? Do they survive a stronger shift?
- **H4 (stage 2):** add k-sparse neuron probes to the 113-dataset harness [[1](https://arxiv.org/abs/2502.16681)]: no published benchmark covers neurons, SAE latents and dense probes together.
- **H5 (stage 3):** rebuild DeepMind's task from public data only [[2](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9)].

---

## Learn more

1. Kantamneni, S., Engels, J., Rajamanoharan, S., Tegmark, M. & Nanda, N. (2025). Are Sparse Autoencoders Useful? A Case Study in Sparse Probing. *ICML, PMLR 267*. [arXiv:2502.16681](https://arxiv.org/abs/2502.16681)
2. Smith, L., Rajamanoharan, S., Conmy, A., McDougall, C., Kramar, J., Lieberum, T., Shah, R. & Nanda, N. (2025). Negative Results for SAEs On Downstream Tasks and Deprioritising SAE Research. *DeepMind Safety Research*. [post](https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9)
3. Gurnee, W., Nanda, N., Pauly, M., Harvey, K., Troitskii, D. & Bertsimas, D. (2023). Finding Neurons in a Haystack: Case Studies with Sparse Probing. [arXiv:2305.01610](https://arxiv.org/abs/2305.01610)

_Last reviewed: 2026-11-12_
