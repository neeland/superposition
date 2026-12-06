---
marp: true
theme: default
paginate: true
math: katex
title: "05 · From disentangled VAEs to modern SAEs"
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
# 05 · From disentangled VAEs to modern SAEs
### Rate-distortion, identifiability, and feature absorption: bridging VAE regularisation to 2024–2026 SAE architectures

`kedro run --pipelines sae,absorption` · notebook `notebooks/05_vaes_to_modern_saes.ipynb`

**Tests:** **H7** (beta-VAE vs sparse dictionaries on Rate-Distortion and MCC), **H8** (feature absorption and Matryoshka SAEs), **H9** (cross-seed dictionary stability)

---

<!-- _class: theory -->

## Theory

**Unifying lens: the Rate-Distortion objective** [1][[2](https://arxiv.org/abs/2410.11179)]

```math
\mathcal{L} = \underbrace{\mathbb{E}\lbrack \lVert h - \hat h \rVert^2 \rbrack}_{\text{Distortion } D} + \beta \thinspace \underbrace{R(f)}_{\text{Rate / complexity}}
```

where $h$ = layer activations; $\hat h = D_{\text{dec}} f + b_d$ = linear reconstruction; $R(f)$ = $D_{\mathrm{KL}}(q(z \mid h) \Vert \mathcal{N}(0, I))$ for a $\beta$-VAE [[1](https://arxiv.org/abs/1711.00464)], $\lVert f \rVert_1$ for ReLU SAEs [[3](https://transformer-circuits.pub/2023/monosemantic-features)], or direct $L_0$ / MDL coding bits for JumpReLU, BatchTopK and MDL-SAEs [2][4][[5](https://arxiv.org/abs/2412.06410)]

- **Why a Gaussian $\beta$-VAE cannot unpack superposition:** an isotropic Gaussian prior is rotationally symmetric, so it tracks the $m$-dimensional subspace without identifying $n > m$ non-orthogonal feature directions [[6](https://arxiv.org/abs/1811.12359)]
- **Why sparsity alone still fails:** minimising $L_0$ on hierarchical concepts incentivises **feature absorption** [[7](https://arxiv.org/abs/2409.14507)] and leaves dictionaries seed-dependent [[8](https://arxiv.org/abs/2501.16615)]

---

## Core ideas

_Click a panel to open it; work through them in order._

<details>
<summary><b>① Rate-Distortion: beta-VAE meets MDL-SAEs</b></summary>

**ELBO rate-distortion tradeoff** [1][[2](https://arxiv.org/abs/2410.11179)]

$\displaystyle D + \beta \thinspace R, \qquad R_{\text{VAE}} = \frac{D_{\mathrm{KL}}(q(z \mid h) \Vert p(z))}{\ln 2}, \qquad R_{\text{MDL}} = \sum_j H_b(p_j) + \sum_j p_j \cdot \frac{1}{2}\log_2\Big(1 + \frac{\mathrm{Var}(f_j \mid f_j \neq 0)}{\sigma_q^2}\Big)$

where $R_{\text{VAE}}$ = mutual-information upper bound in bits [[1](https://arxiv.org/abs/1711.00464)]; $H_b(p_j)$ = binary support entropy of latent $j$; $\sigma_q = 0.05$ = fixed magnitude quantization scale [[2](https://arxiv.org/abs/2410.11179)]. Plotting $(R, 1 - \text{EV})$ puts VAEs and SAEs on one Rate-Distortion plane (**H7**).

</details>

<details>
<summary><b>② Identifiability: Locatello (2019) meets Paulo and Belrose (2025)</b></summary>

**Cross-seed dictionary consistency** [6][[8](https://arxiv.org/abs/2501.16615)]

$\displaystyle \mathrm{SeedMCC} = \frac{1}{2}\Big(\mathrm{MCC}(D^{(a)}, D^{(b)}) + \mathrm{MCC}(D^{(b)}, D^{(a)})\Big)$

where $D^{(a)}, D^{(b)}$ = alive decoder columns of two random seeds trained on the same activations. Locatello et al. [[6](https://arxiv.org/abs/1811.12359)] proved unsupervised VAE disentanglement is unidentifiable without inductive biases; Paulo & Belrose [[8](https://arxiv.org/abs/2501.16615)] found only 30% shared features across seeds at 131K width on Llama 3 8B, with ReLU+L1 more seed-stable than TopK (**H9**).

</details>

<details>
<summary><b>③ JumpReLU and BatchTopK: fixing L1 shrinkage and fixed L0</b></summary>

**JumpReLU with straight-through estimator (STE)** [4][[5](https://arxiv.org/abs/2412.06410)]

$\displaystyle f_j = \mathrm{ReLU}(z_j) \cdot H(\mathrm{ReLU}(z_j) - \theta_j), \qquad L = \lVert h - \hat h \rVert^2 + \lambda_0 \sum_j H(\mathrm{ReLU}(z_j) - \theta_j)$

where $\theta_j = \exp(\log \theta_j)$ = learnable per-latent threshold; $H$ = Heaviside step with rectangle-kernel STE of bandwidth $\varepsilon = 0.05$ [[4](https://arxiv.org/abs/2407.14435)]. `batch_topk` instead keeps the top $B \cdot k$ activations across each batch and uses an EMA threshold at inference [[5](https://arxiv.org/abs/2412.06410)], allowing variable per-example $L_0$.

</details>

<details>
<summary><b>④ Feature absorption on hierarchical concepts</b></summary>

**Parent-feature absorption rate** [[7](https://arxiv.org/abs/2409.14507)]

$\displaystyle \mathrm{Absorption} = \frac{1}{|P|}\sum_{p \in P} \Pr\big(\lvert f_{j^{*}(p)} \rvert \le \tau_p \medspace\big|\medspace \text{child of } p \text{ is active}\big)$

where $j^{*}(p)$ = dictionary latent best aligned with parent $W_p$; $\tau_p$ = 10% of its median parent-only magnitude. When a child always implies its parent, a sparsity-seeking SAE can encode parent + child in a single merged child latent so the parent latent fails to fire [[7](https://arxiv.org/abs/2409.14507)].

</details>

<details>
<summary><b>⑤ Matryoshka SAEs: nested dictionaries against absorption</b></summary>

**Nested prefix reconstruction loss** [[9](https://arxiv.org/abs/2503.17547)]

$\displaystyle L_{\text{Matryoshka}} = \frac{1}{|G|} \sum_{m_g \in G} \lVert h - (D_{:, :m_g} f_{:, :m_g} + b_d) \rVert^2$

where $G$ = nested dictionary widths (`[6, 14, 40]` in `sae`; `[4, 16, 48]` in `absorption`). Forcing the inner prefix $m_1$ to reconstruct $h$ on its own pushes broad parent features into the inner latents so outer child latents have no incentive to absorb them [[9](https://arxiv.org/abs/2503.17547)] (**H8**).

</details>

<details>
<summary><b>⑥ Practice with Socratic tutoring</b></summary>

This repo vendors Jane Street's `socratic-tutor` skill (`.claude/skills/socratic-tutor/`). Ask your coding agent to *"quiz me on Lesson 05"* or *"drill me on Rate-Distortion, identifiability and feature absorption"* for a diagnostic skill map and one-question-at-a-time active recall.

</details>

---

## In code

```python
# BetaVAE: Gaussian bottleneck q(z|h) -> MSE + beta * KL (Alemi 2018)
mu, logvar = self.enc_mu(h - self.b_d), self.enc_logvar(h - self.b_d).clamp(-6.0, 2.0)
kl = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(dim=1)

# Matryoshka SAE: nested prefix reconstruction over widths G (Bussmann 2025)
f = sae.encode(h)
loss = sum(((h - sae.decode(f, g)) ** 2).sum(1).mean() for g in sae.groups) / len(sae.groups)
```

Config: `conf/base/parameters_sae.yml` (`sae`) and `conf/base/parameters_absorption.yml` (`absorption`)

---

## Results: Rate-Distortion and cross-seed stability (`sae`, H7 & H9)

| Dictionary | MCC | Explained variance | Rate (bits) | L0 | Dead latents | Seed MCC | Shared across seeds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| neurons | <!--r:neurons.mcc-->0.718<!--/r--> | <!--r:neurons.explained_variance-->1.000<!--/r--> | <!--r:neurons.coding_bits-->13.1<!--/r--> | <!--r:neurons.l0-->3.5<!--/r--> | <!--r:neurons.dead_fraction-->0.0%<!--/r--> | <!--r:neurons.seed_mcc-->1.000<!--/r--> | <!--r:neurons.shared_fraction-->100.0%<!--/r--> |
| beta-VAE [1][[6](https://arxiv.org/abs/1811.12359)] | <!--r:beta_vae.mcc-->0.901<!--/r--> | <!--r:beta_vae.explained_variance-->0.991<!--/r--> | <!--r:beta_vae.coding_bits-->8.6<!--/r--> | <!--r:beta_vae.l0-->17.9<!--/r--> | <!--r:beta_vae.dead_fraction-->0.0%<!--/r--> | <!--r:beta_vae.seed_mcc-->0.882<!--/r--> | <!--r:beta_vae.shared_fraction-->42.1%<!--/r--> |
| ReLU + L1 [[3](https://transformer-circuits.pub/2023/monosemantic-features)] | <!--r:relu.mcc-->0.998<!--/r--> | <!--r:relu.explained_variance-->1.000<!--/r--> | <!--r:relu.coding_bits-->9.1<!--/r--> | <!--r:relu.l0-->1.4<!--/r--> | <!--r:relu.dead_fraction-->37.0%<!--/r--> | <!--r:relu.seed_mcc-->0.913<!--/r--> | <!--r:relu.shared_fraction-->62.6%<!--/r--> |
| TopK [[10](https://arxiv.org/abs/2406.04093)] | <!--r:topk.mcc-->1.000<!--/r--> | <!--r:topk.explained_variance-->0.985<!--/r--> | <!--r:topk.coding_bits-->10.9<!--/r--> | <!--r:topk.l0-->2.0<!--/r--> | <!--r:topk.dead_fraction-->69.0%<!--/r--> | <!--r:topk.seed_mcc-->0.943<!--/r--> | <!--r:topk.shared_fraction-->75.4%<!--/r--> |
| BatchTopK [[5](https://arxiv.org/abs/2412.06410)] | <!--r:batch_topk.mcc-->0.963<!--/r--> | <!--r:batch_topk.explained_variance-->1.000<!--/r--> | <!--r:batch_topk.coding_bits-->12.0<!--/r--> | <!--r:batch_topk.l0-->2.0<!--/r--> | <!--r:batch_topk.dead_fraction-->47.0%<!--/r--> | <!--r:batch_topk.seed_mcc-->0.870<!--/r--> | <!--r:batch_topk.shared_fraction-->44.9%<!--/r--> |
| JumpReLU [[4](https://arxiv.org/abs/2407.14435)] | <!--r:jumprelu.mcc-->0.913<!--/r--> | <!--r:jumprelu.explained_variance-->0.999<!--/r--> | <!--r:jumprelu.coding_bits-->10.5<!--/r--> | <!--r:jumprelu.l0-->3.2<!--/r--> | <!--r:jumprelu.dead_fraction-->62.5%<!--/r--> | <!--r:jumprelu.seed_mcc-->0.805<!--/r--> | <!--r:jumprelu.shared_fraction-->17.8%<!--/r--> |
| Matryoshka [[9](https://arxiv.org/abs/2503.17547)] | <!--r:matryoshka.mcc-->0.928<!--/r--> | <!--r:matryoshka.explained_variance-->0.982<!--/r--> | <!--r:matryoshka.coding_bits-->12.6<!--/r--> | <!--r:matryoshka.l0-->2.1<!--/r--> | <!--r:matryoshka.dead_fraction-->64.0%<!--/r--> | <!--r:matryoshka.seed_mcc-->0.827<!--/r--> | <!--r:matryoshka.shared_fraction-->28.4%<!--/r--> |

![w:450](figures/05-rate-distortion.png) ![w:450](figures/05-seed-stability.png)

---

## Results: hierarchical feature absorption (`absorption`, H8)

| Dictionary (hierarchical toy, 4 parents + 16 children in $m=8$) | Parent MCC | Child MCC | Absorption rate | Explained variance | Rate (bits) |
| --- | --- | --- | --- | --- | --- |
| neurons | <!--r:abs_neurons.parent_mcc-->0.642<!--/r--> | <!--r:abs_neurons.child_mcc-->0.663<!--/r--> | <!--r:abs_neurons.absorption_rate-->1.9%<!--/r--> | <!--r:abs_neurons.explained_variance-->1.000<!--/r--> | <!--r:abs_neurons.coding_bits-->19.3<!--/r--> |
| beta-VAE [1][[6](https://arxiv.org/abs/1811.12359)] | <!--r:abs_beta_vae.parent_mcc-->0.815<!--/r--> | <!--r:abs_beta_vae.child_mcc-->0.764<!--/r--> | <!--r:abs_beta_vae.absorption_rate-->2.4%<!--/r--> | <!--r:abs_beta_vae.explained_variance-->0.995<!--/r--> | <!--r:abs_beta_vae.coding_bits-->15.5<!--/r--> |
| ReLU + L1 [[3](https://transformer-circuits.pub/2023/monosemantic-features)] | <!--r:abs_relu.parent_mcc-->0.948<!--/r--> | <!--r:abs_relu.child_mcc-->0.849<!--/r--> | <!--r:abs_relu.absorption_rate-->0.3%<!--/r--> | <!--r:abs_relu.explained_variance-->0.998<!--/r--> | <!--r:abs_relu.coding_bits-->29.6<!--/r--> |
| TopK [[10](https://arxiv.org/abs/2406.04093)] | <!--r:abs_topk.parent_mcc-->0.844<!--/r--> | <!--r:abs_topk.child_mcc-->0.871<!--/r--> | <!--r:abs_topk.absorption_rate-->80.4%<!--/r--> | <!--r:abs_topk.explained_variance-->0.939<!--/r--> | <!--r:abs_topk.coding_bits-->9.9<!--/r--> |
| BatchTopK [[5](https://arxiv.org/abs/2412.06410)] | <!--r:abs_batch_topk.parent_mcc-->0.897<!--/r--> | <!--r:abs_batch_topk.child_mcc-->0.824<!--/r--> | <!--r:abs_batch_topk.absorption_rate-->10.1%<!--/r--> | <!--r:abs_batch_topk.explained_variance-->0.994<!--/r--> | <!--r:abs_batch_topk.coding_bits-->13.5<!--/r--> |
| JumpReLU [[4](https://arxiv.org/abs/2407.14435)] | <!--r:abs_jumprelu.parent_mcc-->0.796<!--/r--> | <!--r:abs_jumprelu.child_mcc-->0.794<!--/r--> | <!--r:abs_jumprelu.absorption_rate-->75.0%<!--/r--> | <!--r:abs_jumprelu.explained_variance-->0.998<!--/r--> | <!--r:abs_jumprelu.coding_bits-->17.4<!--/r--> |
| Matryoshka [[9](https://arxiv.org/abs/2503.17547)] | <!--r:abs_matryoshka.parent_mcc-->0.904<!--/r--> | <!--r:abs_matryoshka.child_mcc-->0.816<!--/r--> | <!--r:abs_matryoshka.absorption_rate-->15.0%<!--/r--> | <!--r:abs_matryoshka.explained_variance-->0.993<!--/r--> | <!--r:abs_matryoshka.coding_bits-->13.1<!--/r--> |

![w:460](figures/05-absorption.png) ![w:440](figures/05-absorption-gaps.png)

---

## Questions to take further

- **H7 (VAE vs SAE):** sweeping $\beta$ in `beta_vae` traces a continuous Rate-Distortion curve—does any $\beta$ break rotational symmetry enough to recover superposed features without a sparse/non-negative prior?
- **H8 (absorption vs Matryoshka):** how sensitive is Matryoshka's absorption reduction to matching the inner group width $m_1$ to the true number of parents (4 here)—what happens when $m_1$ is mis-specified?
- **H9 (seed stability):** why does cross-seed overlap drop on overcomplete dictionaries even when ground-truth MCC is near 1.0 (dead/redundant extra latents vs canonical features [8][[11](https://arxiv.org/abs/2502.04878)])?
- **Stage 1 (LM scale):** run `scripts/run_stage1_lm.py` (or `scripts/sagemaker_stage1.sh`) to compare `beta_vae`, neuron poles (**H4**) and public SAEBench architectures on real Pythia-160M / Gemma-2-2B activations.

---

## Learn more

1. Alemi, A. et al. (2018). Fixing a Broken ELBO. *ICML*. [arXiv:1711.00464](https://arxiv.org/abs/1711.00464)
2. Ayonrinde, K., Pearce, M. & Sharkey, L. (2024). Interpretability as Compression: Reconsidering SAE Explanations of Neural Activations with MDL-SAEs. [arXiv:2410.11179](https://arxiv.org/abs/2410.11179)
3. Bricken, T. et al. (2023). Towards Monosemanticity: Decomposing Language Models With Dictionary Learning. *Transformer Circuits Thread*. [transformer-circuits.pub/2023/monosemantic-features](https://transformer-circuits.pub/2023/monosemantic-features)
4. Rajamanoharan, S. et al. (2024). Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders. [arXiv:2407.14435](https://arxiv.org/abs/2407.14435)
5. Bussmann, B., Leask, P. & Nanda, N. (2024). BatchTopK Sparse Autoencoders. [arXiv:2412.06410](https://arxiv.org/abs/2412.06410)
6. Locatello, F. et al. (2019). Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations. *ICML*. [arXiv:1811.12359](https://arxiv.org/abs/1811.12359)
7. Chanin, D. et al. (2024). A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders. [arXiv:2409.14507](https://arxiv.org/abs/2409.14507)
8. Paulo, G. & Belrose, N. (2025). Sparse Autoencoders Trained on the Same Data Learn Different Features. [arXiv:2501.16615](https://arxiv.org/abs/2501.16615)
9. Bussmann, B., Nabeshima, N., Karvonen, A. & Nanda, N. (2025). Learning Multi-Level Features with Matryoshka Sparse Autoencoders. *ICML*. [arXiv:2503.17547](https://arxiv.org/abs/2503.17547)
10. Gao, L. et al. (2024). Scaling and evaluating sparse autoencoders. [arXiv:2406.04093](https://arxiv.org/abs/2406.04093)
11. Leask, P. et al. (2025). Sparse Autoencoders Do Not Find Canonical Units of Analysis. *ICLR*. [arXiv:2502.04878](https://arxiv.org/abs/2502.04878)

_Last reviewed: 2026-12-06_
