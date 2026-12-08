#!/usr/bin/env python3
"""Stage 1 / H4 / H7 real language-model probing benchmark: dense probes, k-sparse neuron
probes, both-poles neuron probes (Cammarata 2026), a beta-VAE fitted on the same LLM
activations, and public SAEs (SAEBench / Gemma Scope via sae-lens) across architectures.

Runs on:
- Local Apple Silicon / CPU with ungated `EleutherAI/pythia-160m` (default)
- Colab GPU (T4 / L4) or AWS SageMaker `ml.g5.xlarge` with `google/gemma-2-2b` / `gemma-2-9b`

Requires the optional `lm` dependencies: `pip install -e ".[lm]" datasets`.
Gated models (Gemma 2) require `HF_TOKEN` (run `scripts/login.sh hf` first).

Example:
    python3 scripts/run_stage1_lm.py --model EleutherAI/pythia-160m --layer 8 --n-samples 512
    python3 scripts/run_stage1_lm.py --model google/gemma-2-2b --layer 12 \\
        --sae-release gemma-scope-2b-pt-res-canonical --sae-id layer_12/width_16k/canonical
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from superposition import findings
from superposition.metrics import explained_variance
from superposition.models import probes, sae
from superposition.models.torch_utils import device

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "08_reporting" / "lm"


def load_text_tasks(n_samples: int, seed: int) -> list[dict]:
    """Public binary text-classification tasks with ID and OOD splits (no downloads until run)."""
    from datasets import load_dataset

    rng = np.random.default_rng(seed)
    tasks = []
    # Task 1: Sentiment ID (SST-2) -> OOD (IMDb movie reviews: domain & length shift)
    sst = load_dataset("nyu-mll/glue", "sst2", split="train")
    idx = rng.choice(len(sst), size=min(n_samples * 2, len(sst)), replace=False)
    half = len(idx) // 2
    imdb = load_dataset("stanfordnlp/imdb", split="test")
    ood_idx = rng.choice(len(imdb), size=min(n_samples, len(imdb)), replace=False)
    tasks.append(
        {
            "name": "sentiment_sst2_to_imdb",
            "train": ([sst[int(i)]["sentence"] for i in idx[:half]], np.array([sst[int(i)]["label"] for i in idx[:half]])),
            "test": ([sst[int(i)]["sentence"] for i in idx[half:]], np.array([sst[int(i)]["label"] for i in idx[half:]])),
            "ood": ([imdb[int(i)]["text"][:400] for i in ood_idx], np.array([imdb[int(i)]["label"] for i in ood_idx])),
        }
    )
    # Tasks 2-5: AG News one-vs-rest topic tasks (4 topics, split first vs second half)
    ag = load_dataset("fancyzhx/ag_news", split="test")
    ag_idx = rng.choice(len(ag), size=min(n_samples * 2, len(ag)), replace=False)
    ag_half = len(ag_idx) // 2
    texts_tr = [ag[int(i)]["text"][:300] for i in ag_idx[:ag_half]]
    texts_te = [ag[int(i)]["text"][:300] for i in ag_idx[ag_half:]]
    y_tr = np.array([ag[int(i)]["label"] for i in ag_idx[:ag_half]])
    y_te = np.array([ag[int(i)]["label"] for i in ag_idx[ag_half:]])
    for cls, name in [(0, "world"), (1, "sports"), (2, "business"), (3, "scitech")]:
        tasks.append(
            {
                "name": f"agnews_{name}",
                "train": (texts_tr, (y_tr == cls).astype(int)),
                "test": (texts_te, (y_te == cls).astype(int)),
                "ood": (texts_te, (y_te == cls).astype(int)),
            }
        )
    return tasks


@torch.no_grad()
def extract_residual(
    model_name: str,
    layer: int,
    texts: list[str],
    hook: str = "resid_post",
    batch_size: int = 32,
    max_length: int = 128,
) -> np.ndarray:
    """Mean-pooled residual-stream activations at `layer` (`resid_pre` or `resid_post`)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = device()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(dev).eval()
    hs_idx = layer if hook == "resid_pre" else layer + 1
    acts = []
    for i in range(0, len(texts), batch_size):
        enc = tok(
            texts[i : i + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(dev)
        out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[hs_idx].float()  # (B, T, d_model)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(1) / mask.sum(1).clamp_min(1.0)
        acts.append(pooled.cpu().numpy())
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(acts, axis=0)


def fit_local_beta_vae(h_train: np.ndarray, n_latents: int = 128, beta: float = 0.05) -> dict:
    """Fit our BetaVAE baseline on the exact same LLM activations (H7 at LM scale)."""
    acts = {"h": h_train.astype(np.float32), "W": np.eye(h_train.shape[1], dtype=np.float32)}
    bundle, _, scores = sae.fit(
        {"kind": "beta_vae", "seed": 0, "n_latents": n_latents, "beta": beta},
        acts,
        {"steps": 1500, "batch_size": 256, "lr": 1e-3, "n_runs": 1},
    )
    return {"bundle": bundle, "score": scores["runs"][0]}


def load_sae_lens(release: str, sae_id: str):
    """Load a public SAE from `sae-lens` once on the active device."""
    from sae_lens import SAE as LensSAE

    dev = device()
    loaded = LensSAE.from_pretrained(release=release, sae_id=sae_id, device=str(dev))
    lens_sae = loaded[0] if isinstance(loaded, tuple) else loaded
    lens_sae.eval()
    return lens_sae, dev


def encode_sae_lens(
    lens_sae, dev: torch.device, h: np.ndarray, batch_size: int = 256
) -> tuple[np.ndarray, dict]:
    """Encode activations in batches with an already-loaded `sae-lens` SAE and measure EV + L0."""
    f_chunks, h_hat_chunks = [], []
    with torch.no_grad():
        for i in range(0, len(h), batch_size):
            ht = torch.as_tensor(h[i : i + batch_size], dtype=torch.float32, device=dev)
            f = lens_sae.encode(ht)
            h_hat = lens_sae.decode(f)
            f_chunks.append(f.cpu().numpy())
            h_hat_chunks.append(h_hat.cpu().numpy())
    f_np = np.concatenate(f_chunks, axis=0)
    h_hat_np = np.concatenate(h_hat_chunks, axis=0)
    stats = {
        "explained_variance": explained_variance(h, h_hat_np),
        "l0": float((f_np > 0).sum(1).mean()),
        "coding_bits": sae.mdl_bits(f_np),
    }
    return f_np, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="EleutherAI/pythia-70m-deduped")
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--hook", choices=["resid_post", "resid_pre"], default="resid_post")
    ap.add_argument("--n-samples", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument(
        "--sae",
        action="append",
        default=[],
        help="Public sae-lens spec as `label=release::sae_id` (repeatable)",
    )
    ap.add_argument("--k", type=int, default=16, help="Sparsity k for sparse probes")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_text_tasks(args.n_samples, args.seed)
    # Extract activations once per unique text split across tasks
    cache: dict[tuple[str, ...], np.ndarray] = {}

    def get_acts(texts: list[str]) -> np.ndarray:
        key = (texts[0], texts[-1], str(len(texts)))
        if key not in cache:
            cache[key] = extract_residual(args.model, args.layer, texts, hook=args.hook)
        return cache[key]

    all_train = np.concatenate([get_acts(t["train"][0]) for t in tasks], axis=0)
    vae = fit_local_beta_vae(all_train)

    # Pre-load each requested public SAE once and measure its reconstruction / Rate-Distortion
    sae_cache: dict[str, tuple] = {}
    sae_rd: dict[str, dict] = {
        "beta_vae": {
            "explained_variance": vae["score"]["explained_variance"],
            "l0": vae["score"]["l0"],
            "coding_bits": vae["score"]["coding_bits"],
        }
    }
    for spec in args.sae:
        label, rest = spec.split("=", 1)
        release, sae_id = rest.split("::", 1)
        lens_sae, sdev = load_sae_lens(release, sae_id)
        sae_cache[label] = (lens_sae, sdev)
        _, stats = encode_sae_lens(lens_sae, sdev, all_train)
        sae_rd[label] = stats

    rows = []
    for t in tasks:
        h_tr, y_tr = get_acts(t["train"][0]), t["train"][1]
        h_te, y_te = get_acts(t["test"][0]), t["test"][1]
        h_oo, y_oo = get_acts(t["ood"][0]), t["ood"][1]

        arms: dict[str, tuple[dict[str, np.ndarray], int | None]] = {
            "dense_probe": ({"train": h_tr, "test": h_te, "ood": h_oo}, None),
            f"neuron_k{args.k}": ({"train": h_tr, "test": h_te, "ood": h_oo}, args.k),
            f"neuron_poles_k{args.k}": (
                {
                    "train": probes.expand_poles(h_tr),
                    "test": probes.expand_poles(h_te),
                    "ood": probes.expand_poles(h_oo),
                },
                args.k,
            ),
            f"beta_vae_k{args.k}": (
                {
                    "train": sae.encode(vae["bundle"], h_tr),
                    "test": sae.encode(vae["bundle"], h_te),
                    "ood": sae.encode(vae["bundle"], h_oo),
                },
                args.k,
            ),
        }
        for label, (lens_sae, sdev) in sae_cache.items():
            f_tr, _ = encode_sae_lens(lens_sae, sdev, h_tr)
            f_te, _ = encode_sae_lens(lens_sae, sdev, h_te)
            f_oo, _ = encode_sae_lens(lens_sae, sdev, h_oo)
            arms[f"{label}_k{args.k}"] = ({"train": f_tr, "test": f_te, "ood": f_oo}, args.k)

        for arm, (z, k) in arms.items():
            auc = probes.probe_task(
                (z["train"], y_tr), {"test": (z["test"], y_te), "ood": (z["ood"], y_oo)}, k=k
            )
            rows.append(
                {
                    "task": t["name"],
                    "method": arm,
                    "auroc_test": auc["test"],
                    "auroc_ood": auc["ood"],
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "stage1_rows.csv", index=False)
    board = df.groupby("method")[["auroc_test", "auroc_ood"]].agg(["mean", "std"])
    board.to_csv(out_dir / "leaderboard.csv")
    losses = {
        m: 1.0 - g.sort_values("task")["auroc_ood"].to_numpy()
        for m, g in df.groupby("method")
    }
    found = findings.gaps(losses)
    found.to_csv(out_dir / "findings.csv", index=False)
    meta = {
        "model": args.model,
        "layer": args.layer,
        "hook": args.hook,
        "n_samples": args.n_samples,
        "k": args.k,
        "dictionaries": sae_rd,
    }
    (out_dir / "stage1_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("\nDictionary Rate-Distortion on real LLM activations:")
    print(pd.DataFrame(sae_rd).T.round(4).to_string())
    print("\nProbing leaderboard:")
    print(board.round(4))
    print("\nPaired OOD gaps (Holm-adjusted):")
    print(found[["worse", "better", "gap", "ci_low", "ci_high", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
