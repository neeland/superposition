# `models/`

Model code. Each docstring names its paper and every deviation from it, with the reason.

```mermaid
flowchart LR
    utils["torch_utils.py<br/>seed, device, Adam loop"] --> toy["toy.py<br/>ReLU output model<br/>(Elhage 2022)"]
    utils --> sae["sae.py<br/>ReLU, TopK, neurons<br/>(Bricken 2023, Gao 2024)"]
    utils --> tx["transformer.py<br/>modular addition<br/>(Nanda 2023)"]
    toy -- "activations h, true directions W" --> sae
    sae -- latents --> probes["probes.py<br/>dense and k-sparse probes<br/>(Kantamneni 2025)"]
    sae -- "SAE on MLP neurons" --> tx
    init["__init__.py"]
```

| File | Holds |
| --- | --- |
| `__init__.py` | what each module is for |
| `torch_utils.py` | seeding, device choice (CUDA, MPS, CPU), parameter counts, a shared Adam loop |
| `toy.py` | `ToyModel`, the sparse feature sampler, the paper's read-outs of `W` (`geometry`) |
| `sae.py` | `SAE` (ReLU + L1, TopK), the neuron basis as a dictionary, scoring against true features |
| `probes.py` | dense and k-sparse logistic probes with latent selection by mean difference |
| `transformer.py` | the one-layer transformer, its dataset, and the Fourier read-outs (`single_frequency_fve`, `embedding_spectrum`) |
