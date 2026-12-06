# Disentangled VAEs to Modern Sparse Autoencoders

A conceptual bridge for researchers coming from information-theoretic VAE regularization
($\beta$-VAE, Rate-Distortion, unsupervised disentanglement) into mechanistic interpretability.

## 1. Same Rate-Distortion Objective, Different Priors

| Concept | Disentangled VAEs | Sparse Autoencoders (SAEs) |
| --- | --- | --- |
| Distortion | $\mathbb{E}[\lVert h - \hat h \rVert^2]$ | $\mathbb{E}[\lVert h - \hat h \rVert^2]$ |
| Rate / Regularizer | $\beta \cdot D_{\mathrm{KL}}(q(z \mid h) \Vert \mathcal{N}(0, I))$ (Alemi 2018) | $\lambda \lVert f \rVert_1$, fixed $L_0$ (TopK), batch $L_0$ (BatchTopK), STE $L_0$ (JumpReLU), or MDL bits (Ayonrinde 2024) |
| Latent dimensionality | Bottleneck or matched ($M \le d$) | Overcomplete ($M \gg d$) |
| Symmetry breaking | Isotropic Gaussian prior is rotationally invariant (diagonal posterior aligns to PCA directions, not superposed features) | Non-negativity + overcomplete sparsity breaks rotational symmetry and recovers $n > m$ non-orthogonal directions |

## 2. Same Identifiability Wall (Locatello 2019 ↔ Paulo & Belrose 2025)

- **VAEs:** Locatello et al. (2019, `arXiv:1811.12359`) proved unsupervised disentanglement is impossible without inductive biases on both models and data, and higher disentanglement does not reliably improve downstream sample complexity.
- **SAEs:** Paulo & Belrose (2025, `arXiv:2501.16615`) showed SAEs trained on identical LLM activations with different random seeds share only ~30% of features at 131K width on Llama 3 8B (ReLU+L1 more stable than TopK); Leask et al. (2025, `arXiv:2502.04878`) showed via stitching & meta-SAEs that SAEs do not find canonical atomic units.

## 3. Sparsity Pathologies & Nested Dictionaries

- **Feature Absorption** (Chanin et al. 2024, `arXiv:2409.14507`): when concepts form a hierarchy (child implies parent), minimizing $L_0$ incentivizes merging the parent direction into child latents so the parent latent fails to fire whenever a child is present.
- **Matryoshka SAEs** (Bussmann et al. 2025, `arXiv:2503.17547`): training nested prefix dictionaries forces inner narrow prefixes to reconstruct coarse/parent features first, preventing outer latents from absorbing them.
