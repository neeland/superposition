---
marp: true
theme: default
paginate: true
math: katex
title: "01 · Toy models of superposition"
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
# 01 · Toy models of superposition
### When does a network store more features than it has dimensions?

`kedro run --pipeline toy` · notebook `notebooks/01_toy_models.ipynb`

**Reproduces:** Elhage et al. (2022) [[1](https://transformer-circuits.pub/2022/toy_model/)], "Demonstrating Superposition", Basic Results ($n = 20$, $m = 5$)

---

<!-- _class: theory -->

## Theory

**Model: ReLU output model** [[1](https://transformer-circuits.pub/2022/toy_model/)]

```math
h = W x, \qquad x' = \mathrm{ReLU}(W^{\top} h + b), \qquad L = \sum_x \sum_i I_i \thinspace (x_i - x'_i)^2
```

where $x$ = $n$ input features, each zero with probability $S$ (the sparsity) and otherwise uniform on $[0, 1]$; $h$ = $m < n$ hidden dimensions; $W$ = the $m \times n$ embedding, column $W_i$ is feature $i$'s direction; $b$ = a bias; $I_i$ = the importance of feature $i$

- Dense features: the model keeps the $m$ most important features, orthogonally, like a linear model
- Sparse features: it keeps more than $m$, in non-orthogonal directions: superposition

---

## Core ideas

_Click a panel to open it; work through them in order._

<details>
<summary><b>① Features, sparsity, importance</b></summary>

Here $n = 20$, $m = 5$ and $I_i = 0.7^i$ (the paper's basic experiment). `p_active` in `conf/base/parameters_toy.yml` is $1 - S$: `dense` 1.0, `sparse` 0.1, `very_sparse` 0.01. The last two are our picks inside the paper's range.

</details>

<details>
<summary><b>② Is a feature represented?</b></summary>

**Norm of a feature's direction** [[1](https://transformer-circuits.pub/2022/toy_model/)]

$\displaystyle \lVert W_i \rVert \approx 1 \text{ if represented}, \quad \approx 0 \text{ if not}$

where $W_i$ = column $i$ of $W$. We count a feature as represented when $\lVert W_i \rVert > 0.5$ (`toy.analysis.represented_norm`).

</details>

<details>
<summary><b>③ Does it share its direction?</b></summary>

**Interference of feature i** [[1](https://transformer-circuits.pub/2022/toy_model/)]

$\displaystyle \sum_{j \neq i} (\hat W_i \cdot W_j)^2$

where $\hat W_i$ = the unit vector of $W_i$. Zero = orthogonal to every other feature; one or more = other features can activate its direction as strongly as it does itself.

</details>

<details>
<summary><b>④ Dimensions per feature</b></summary>

**Dimensions per feature** [[1](https://transformer-circuits.pub/2022/toy_model/)]

$\displaystyle D^{*} = \frac{m}{\lVert W \rVert_F^2}$

where $\lVert W \rVert_F^2$ = the squared Frobenius norm, roughly the number of features represented. $D^{*} = 1$: one dimension each; $D^{*} = 1/2$: features in antipodal pairs.

</details>

<details>
<summary><b>⑤ How it is fitted here</b></summary>

Adam, learning rate 0.001, batches of 1,024 fresh samples, 10,000 steps, <!--r:dense.n_runs-->5<!--/r--> seeds. The article's text states none of these: they are ours, chosen so the loss is flat. Device: Apple MPS when present.

</details>

<details>
<summary><b>⑥ What this does not show</b></summary>

The features are independent by construction, so nothing is "related". The model shows that superposition as a count can happen; it cannot show whether a real network packs unrelated things or merges related ones (hypothesis H3) [[2](https://already-clean.goodfire.com/)].

</details>

---

## In code

```python
class ToyModel(nn.Module):
    def hidden(self, x):            # h = W x
        return x @ self.W.T
    def forward(self, x):           # x' = ReLU(W^T h + b)
        out = self.hidden(x) @ self.W + self.b
        return torch.relu(out) if self.relu else out
```

Config: `conf/base/parameters_toy.yml` → `toy.models.<name>`

---

## Results: reconciled to Elhage et al. (2022) [[1](https://transformer-circuits.pub/2022/toy_model/)], Basic Results

| Model | Paper | Published | This repo (mean over seeds) | Status |
| --- | --- | --- | --- | --- |
| linear | learns the top $m$ features | 5 | <!--r:linear.n_represented-->5.0<!--/r--> | <!--r:linear.status-->PASS<!--/r--> |
| dense ($1 - S = 1$) | behaves the same | 5 | <!--r:dense.n_represented-->5.0<!--/r--> | <!--r:dense.status-->PASS<!--/r--> |
| sparse ($1 - S = 0.1$) | more than $m$ (figure only) | n/a | <!--r:sparse.n_represented-->9.2<!--/r--> | <!--r:sparse.status-->not reconciled<!--/r--> |
| very sparse ($1 - S = 0.01$) | more than $m$ (figure only) | n/a | <!--r:very_sparse.n_represented-->11.8<!--/r--> | <!--r:very_sparse.status-->not reconciled<!--/r--> |
| correlated pairs ($1 - S = 0.1$, H3) | correlated features (figure only) | n/a | <!--r:correlated.n_represented-->11.0<!--/r--> | <!--r:correlated.status-->not reconciled<!--/r--> |
| hierarchical (4 parents + 16 children, $m=8$, H8) | parent-child tree | n/a | <!--r:hierarchical.n_represented-->20.0<!--/r--> | <!--r:hierarchical.status-->not reconciled<!--/r--> |

![w:520](figures/01-represented.png)

---

## Diagnostics

![w:320](figures/01-wtw-dense.png) ![w:320](figures/01-wtw-sparse.png) ![w:320](figures/01-wtw-correlated.png)

Dense: a diagonal block of five features. Sparse: more features, with off-diagonal interference. Dimensions per feature: dense <!--r:dense.dims_per_feature-->1.000<!--/r-->, sparse <!--r:sparse.dims_per_feature-->0.551<!--/r-->, very sparse <!--r:very_sparse.dims_per_feature-->0.373<!--/r-->. **H3 (correlated pairs):** within-group interference <!--r:correlated.within_interference-->0.175<!--/r--> vs across-group <!--r:correlated.across_interference-->0.104<!--/r--> (independent sparse control: <!--r:sparse.within_interference-->0.142<!--/r--> vs <!--r:sparse.across_interference-->0.106<!--/r-->).

---

## Questions to take further

- **H3:** give the features structure (correlated groups). Does interference stay within groups?
- Does the count of represented features move with the threshold 0.5? With the seed (see the `_sd` metrics)?
- The paper's uniform case ($n = 400$, $m = 30$) reports $D^{*}$ "sticky" at 1/2: add it as a namespace and check.

---

## Learn more

1. Elhage, N. et al. (2022). Toy Models of Superposition. *Transformer Circuits Thread*. [transformer-circuits.pub/2022/toy_model](https://transformer-circuits.pub/2022/toy_model/)
2. Cammarata, N. (2026). Neural Networks Are Already Clean. *Goodfire* (informal essay). [already-clean.goodfire.com](https://already-clean.goodfire.com/)

_Last reviewed: 2026-11-12_
