#!/usr/bin/env python3
"""Stage 1 / H4 / H7 / H8 real language-model probing benchmark: dense probes, k-sparse
neuron probes, both-poles neuron probes (Cammarata 2026), a beta-VAE fitted on the same LLM
activations, and public SAEs (SAEBench / OpenAI TopK / Gemma Scope via `sae-lens` or direct
Hugging Face `dictionary_learning` checkpoints) across architectures.

Runs on:
- Local Apple Silicon / CPU with ungated `EleutherAI/pythia-70m-deduped` / `pythia-160m-deduped`
- Google Colab GPU (`scripts/colab_run.sh`) or AWS SageMaker (`scripts/sagemaker_stage1.sh`)

Requires the optional `lm` dependencies: `pip install -e ".[lm]" datasets`.
Gated models (Gemma 2) require `HF_TOKEN` (run `scripts/login.sh hf` first).

Example:
    python3 scripts/run_stage1_lm.py --model EleutherAI/pythia-160m-deduped --layer 8 \\
        --suite full --n-samples 512 --ks 1,16 --exclude-bos
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from superposition import findings
from superposition.metrics import explained_variance
from superposition.models import probes, sae
from superposition.models.torch_utils import device

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "08_reporting" / "lm"


def _sample_split(ds, n: int, rng: np.random.Generator, text_fn, label_fn):
    idx = rng.choice(len(ds), size=min(n, len(ds)), replace=False)
    texts = [text_fn(ds[int(i)]) for i in idx]
    labels = np.array([int(label_fn(ds[int(i)])) for i in idx], dtype=int)
    return texts, labels


def _split_in_two(ds, n: int, rng: np.random.Generator, text_fn, label_fn):
    idx = rng.choice(len(ds), size=min(n * 2, len(ds)), replace=False)
    half = len(idx) // 2
    tr = (
        [text_fn(ds[int(i)]) for i in idx[:half]],
        np.array([int(label_fn(ds[int(i)])) for i in idx[:half]], dtype=int),
    )
    te = (
        [text_fn(ds[int(i)]) for i in idx[half:]],
        np.array([int(label_fn(ds[int(i)])) for i in idx[half:]], dtype=int),
    )
    return tr, te


def load_text_tasks(n_samples: int, seed: int, suite: str = "full") -> list[dict]:
    """Public parquet-native binary text-classification tasks with ID and OOD splits."""
    from datasets import load_dataset

    rng = np.random.default_rng(seed)
    tasks: list[dict] = []

    # 1. Sentiment ID (SST-2) -> OOD (IMDb movie reviews: domain & length shift)
    sst = load_dataset("nyu-mll/glue", "sst2", split="train")
    sst_tr, sst_te = _split_in_two(sst, n_samples, rng, lambda r: r["sentence"], lambda r: r["label"])
    imdb_te_ds = load_dataset("stanfordnlp/imdb", split="test")
    imdb_ood = _sample_split(
        imdb_te_ds, n_samples, rng, lambda r: r["text"][:400], lambda r: r["label"]
    )
    tasks.append({"name": "sentiment_sst2_to_imdb", "train": sst_tr, "test": sst_te, "ood": imdb_ood})

    # 2-5. AG News one-vs-rest topics: train/test on headline prefix, OOD on article body shift
    ag = load_dataset("fancyzhx/ag_news", split="test")
    ag_idx = rng.choice(len(ag), size=min(n_samples * 3, len(ag)), replace=False)
    c1, c2 = len(ag_idx) // 3, 2 * len(ag_idx) // 3
    if suite == "pilot":
        ag_tr_t = [ag[int(i)]["text"][:300] for i in ag_idx[:c1]]
        ag_te_t = [ag[int(i)]["text"][:300] for i in ag_idx[c1:c2]]
        ag_oo_t = ag_te_t
        y_oo_ag = np.array([ag[int(i)]["label"] for i in ag_idx[c1:c2]], dtype=int)
    else:
        # Genuine length/register shift: train & ID test on short headline (<=100 chars),
        # OOD on disjoint article bodies (chars 100..400).
        ag_tr_t = [ag[int(i)]["text"][:100] for i in ag_idx[:c1]]
        ag_te_t = [ag[int(i)]["text"][:100] for i in ag_idx[c1:c2]]
        ag_oo_t = [ag[int(i)]["text"][100:400] or ag[int(i)]["text"][:300] for i in ag_idx[c2:]]
        y_oo_ag = np.array([ag[int(i)]["label"] for i in ag_idx[c2:]], dtype=int)
    y_tr_ag = np.array([ag[int(i)]["label"] for i in ag_idx[:c1]], dtype=int)
    y_te_ag = np.array([ag[int(i)]["label"] for i in ag_idx[c1:c2]], dtype=int)
    for cls, name in [(0, "world"), (1, "sports"), (2, "business"), (3, "scitech")]:
        tasks.append(
            {
                "name": f"agnews_{name}",
                "train": (ag_tr_t, (y_tr_ag == cls).astype(int)),
                "test": (ag_te_t, (y_te_ag == cls).astype(int)),
                "ood": (ag_oo_t, (y_oo_ag == cls).astype(int)),
            }
        )
    if suite == "pilot":
        return tasks

    # 6-7. Additional sentiment domain-shift pairs
    rt = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="test")
    rt_ood = _sample_split(rt, n_samples, rng, lambda r: r["text"][:400], lambda r: r["label"])
    tasks.append({"name": "sentiment_sst2_to_rotten", "train": sst_tr, "test": sst_te, "ood": rt_ood})

    imdb_tr_ds = load_dataset("stanfordnlp/imdb", split="train")
    imdb_tr, imdb_te = _split_in_two(
        imdb_tr_ds, n_samples, rng, lambda r: r["text"][:400], lambda r: r["label"]
    )
    tasks.append({"name": "sentiment_imdb_to_sst2", "train": imdb_tr, "test": imdb_te, "ood": sst_te})

    # 8-11. TweetEval social pragmatics & safety/toxicity (train vs test split)
    for subset, tname, pos_fn in [
        ("irony", "tweeteval_irony", lambda r: r["label"] == 1),
        ("hate", "tweeteval_hate", lambda r: r["label"] == 1),
        ("offensive", "tweeteval_offensive", lambda r: r["label"] == 1),
        ("sentiment", "tweeteval_sentiment_pos", lambda r: r["label"] == 2),
    ]:
        ds_tr = load_dataset("cardiffnlp/tweet_eval", subset, split="train")
        ds_te = load_dataset("cardiffnlp/tweet_eval", subset, split="test")
        tr, id_te = _split_in_two(ds_tr, n_samples, rng, lambda r: r["text"][:300], pos_fn)
        oo = _sample_split(ds_te, n_samples, rng, lambda r: r["text"][:300], pos_fn)
        tasks.append({"name": tname, "train": tr, "test": id_te, "ood": oo})

    # 12-14. GLUE linguistic acceptability (CoLA), paraphrase (MRPC), NLI (QNLI)
    for subset, tname, text_fn in [
        ("cola", "cola_grammaticality", lambda r: r["sentence"][:300]),
        ("mrpc", "mrpc_paraphrase", lambda r: (r["sentence1"] + " | " + r["sentence2"])[:350]),
        ("qnli", "qnli_entailment", lambda r: (r["question"] + " | " + r["sentence"])[:350]),
    ]:
        ds_tr = load_dataset("nyu-mll/glue", subset, split="train")
        ds_val = load_dataset("nyu-mll/glue", subset, split="validation")
        tr, id_te = _split_in_two(ds_tr, n_samples, rng, text_fn, lambda r: r["label"])
        oo = _sample_split(ds_val, n_samples, rng, text_fn, lambda r: r["label"])
        tasks.append({"name": tname, "train": tr, "test": id_te, "ood": oo})

    # 15. BoolQ reading-comprehension yes/no
    bq_tr = load_dataset("google/boolq", split="train")
    bq_val = load_dataset("google/boolq", split="validation")
    bq_fn = lambda r: (r["question"] + " | " + r["passage"])[:350]  # noqa: E731
    tr, id_te = _split_in_two(bq_tr, n_samples, rng, bq_fn, lambda r: int(bool(r["answer"])))
    oo = _sample_split(bq_val, n_samples, rng, bq_fn, lambda r: int(bool(r["answer"])))
    tasks.append({"name": "boolq_yesno", "train": tr, "test": id_te, "ood": oo})

    # 16. DBpedia-14 encyclopedic entity type (Company vs rest)
    db_te = load_dataset("fancyzhx/dbpedia_14", split="test")
    db_tr, db_id = _split_in_two(
        db_te, n_samples, rng, lambda r: r["content"][:300], lambda r: r["label"] == 0
    )
    db_oo = _sample_split(
        load_dataset("fancyzhx/dbpedia_14", split="train"),
        n_samples,
        rng,
        lambda r: r["content"][:300],
        lambda r: r["label"] == 0,
    )
    tasks.append({"name": "dbpedia_company", "train": db_tr, "test": db_id, "ood": db_oo})
    return tasks


@torch.no_grad()
def extract_residual(
    model_name: str,
    layer: int,
    texts: list[str],
    hook: str = "resid_post",
    exclude_bos: bool = True,
    batch_size: int = 32,
    max_length: int = 128,
    loaded: tuple | None = None,
) -> np.ndarray:
    """Mean-pooled residual-stream activations at `layer` (`resid_pre` or `resid_post`).

    When `exclude_bos=True`, token position 0 is excluded from the mean pool whenever a
    sequence has at least 2 tokens, avoiding GPT-2 / Pythia position-0 norm outliers.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = device()
    if loaded is not None:
        model, tok = loaded
    else:
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(dev).eval()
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
        mask = enc["attention_mask"].float().clone()
        if exclude_bos and mask.shape[1] > 1:
            has_more = mask.sum(dim=1) > 1
            mask[has_more, 0] = 0.0
        m3 = mask.unsqueeze(-1)
        pooled = (h * m3).sum(1) / m3.sum(1).clamp_min(1.0)
        acts.append(pooled.cpu().numpy())
    if loaded is None:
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


class HubDictLearningSAE:
    """Minimal inference wrapper for Hugging Face `dictionary_learning` / SAEBench checkpoints."""

    def __init__(self, cfg: dict, sd: dict[str, torch.Tensor], dev: torch.device):
        self.cfg = cfg
        self.cls = cfg.get("dict_class", "AutoEncoder")
        self.k = cfg.get("k")
        self.sd = {k: v.to(dev).float() for k, v in sd.items()}

    def _b_dec(self) -> torch.Tensor:
        for key in ("b_dec", "bias", "decoder_bias"):
            if key in self.sd:
                return self.sd[key]
        raise KeyError(f"No decoder bias found in {list(self.sd)}")

    def _w_enc(self) -> torch.Tensor:
        if "W_enc" in self.sd:
            return self.sd["W_enc"]
        return self.sd["encoder.weight"].T

    def _b_enc(self) -> torch.Tensor:
        return self.sd["b_enc"] if "b_enc" in self.sd else self.sd["encoder.bias"]

    def _w_dec(self) -> torch.Tensor:
        if "W_dec" in self.sd:
            return self.sd["W_dec"]
        return self.sd["decoder.weight"].T

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        b_dec = self._b_dec()
        w_enc = self._w_enc()
        if self.cls == "JumpReluAutoEncoder":
            pre = F.relu(x @ w_enc + self._b_enc())
            return pre * (pre > self.sd["threshold"]).float()
        xc = x - b_dec
        if self.cls == "GatedAutoEncoder":
            pre_gate = xc @ w_enc + self.sd["gate_bias"]
            gate = (pre_gate > 0).float()
            mag = F.relu((xc @ w_enc) * torch.exp(self.sd["r_mag"]) + self.sd["mag_bias"])
            return gate * mag
        pre = F.relu(xc @ w_enc + self._b_enc())
        if self.cls == "AutoEncoderTopK" and self.k:
            vals, idx = torch.topk(pre, k=int(self.k), dim=-1)
            out = torch.zeros_like(pre)
            return out.scatter(-1, idx, vals)
        if self.cls in ("BatchTopKSAE", "MatryoshkaBatchTopKSAE"):
            thr = self.sd.get("threshold")
            if thr is not None and float(thr.max()) > 0:
                return pre * (pre > thr).float()
            if self.k:
                vals, idx = torch.topk(pre, k=int(self.k), dim=-1)
                out = torch.zeros_like(pre)
                return out.scatter(-1, idx, vals)
        return pre

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self._w_dec() + self._b_dec()


def load_public_sae(release: str, sae_id: str):
    """Load a public SAE either from `hf://repo_id::subfolder` or `sae-lens`."""
    dev = device()
    if release.startswith("hf://"):
        from huggingface_hub import hf_hub_download

        repo_id = release[len("hf://") :]
        cfg_path = hf_hub_download(repo_id=repo_id, filename=f"{sae_id}/config.json")
        ae_path = hf_hub_download(repo_id=repo_id, filename=f"{sae_id}/ae.pt")
        cfg = json.loads(Path(cfg_path).read_text()).get("trainer", {})
        sd = torch.load(ae_path, map_location="cpu", weights_only=True)
        print(f"Loaded Hub SAE {repo_id}/{sae_id} ({cfg.get('dict_class')})", flush=True)
        return HubDictLearningSAE(cfg, sd, dev), dev

    from sae_lens import SAE as LensSAE

    loaded = LensSAE.from_pretrained(release=release, sae_id=sae_id, device=str(dev))
    lens_sae = loaded[0] if isinstance(loaded, tuple) else loaded
    lens_sae.eval()
    return lens_sae, dev


def encode_sae(sae_obj, dev: torch.device, h: np.ndarray, batch_size: int = 256) -> tuple[np.ndarray, dict]:
    """Encode activations in batches with a loaded SAE and measure EV, L0, and MDL bits."""
    f_chunks, h_hat_chunks = [], []
    with torch.no_grad():
        for i in range(0, len(h), batch_size):
            ht = torch.as_tensor(h[i : i + batch_size], dtype=torch.float32, device=dev)
            f = sae_obj.encode(ht)
            h_hat = sae_obj.decode(f)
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


def _paired_findings_with_effects(df: pd.DataFrame) -> pd.DataFrame:
    """Paired Holm-adjusted gaps plus Cohen's d_z and win-rate across tasks."""
    losses = {
        m: 1.0 - g.sort_values("task")["auroc_ood"].to_numpy()
        for m, g in df.groupby("method")
    }
    found = findings.gaps(losses)
    if found.empty:
        return found
    dzs, wins = [], []
    for row in found.itertuples():
        diff = losses[row.worse] - losses[row.better]
        sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        dzs.append(float(np.mean(diff) / sd) if sd > 0 else 0.0)
        wins.append(float(np.mean(diff > 0)))
    found["cohens_dz"] = dzs
    found["win_rate"] = wins
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="EleutherAI/pythia-70m-deduped")
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--hook", choices=["resid_post", "resid_pre"], default="resid_post")
    ap.add_argument("--suite", choices=["pilot", "full"], default="full")
    ap.add_argument("--n-samples", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument(
        "--exclude-bos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude token position 0 when mean-pooling (avoids GPT-2/Pythia BOS norm spikes)",
    )
    ap.add_argument(
        "--sae",
        action="append",
        default=[],
        help="Public SAE spec as `label=release::sae_id` or `label=hf://repo_id::subfolder`",
    )
    ap.add_argument("--k", type=int, default=16, help="Primary sparsity k (used if --ks omitted)")
    ap.add_argument("--ks", default="", help="Comma-separated k values, e.g. `1,16`")
    args = ap.parse_args()

    ks = [int(x) for x in args.ks.split(",") if x.strip()] if args.ks else [args.k]
    primary_k = max(ks)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_text_tasks(args.n_samples, args.seed, suite=args.suite)
    print(f"Loaded {len(tasks)} tasks (suite={args.suite}, n_samples={args.n_samples})", flush=True)

    # Load base LM once, extract all unique text splits, then free VRAM before loading SAEs
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = device()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_model = [AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(dev).eval()]

    cache: dict[tuple[str, ...], np.ndarray] = {}

    def get_acts(texts: list[str]) -> np.ndarray:
        key = (texts[0][:80], texts[-1][:80], str(len(texts)))
        if key not in cache:
            cache[key] = extract_residual(
                args.model,
                args.layer,
                texts,
                hook=args.hook,
                exclude_bos=args.exclude_bos,
                loaded=(base_model[0], tok),
            )
        return cache[key]

    for t in tasks:
        for split in ("train", "test", "ood"):
            get_acts(t[split][0])
    base_model.clear()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Fit beta-VAE on deduplicated training activations across tasks
    seen_keys: set[tuple[str, ...]] = set()
    train_chunks = []
    for t in tasks:
        texts = t["train"][0]
        key = (texts[0][:80], texts[-1][:80], str(len(texts)))
        if key not in seen_keys:
            seen_keys.add(key)
            train_chunks.append(get_acts(texts))
    all_train = np.concatenate(train_chunks, axis=0)
    vae = fit_local_beta_vae(all_train)

    # Pre-load each requested public SAE once and measure Rate-Distortion
    sae_cache: dict[str, tuple] = {}
    sae_rd: dict[str, dict] = {
        "beta_vae": {
            "explained_variance": vae["score"]["explained_variance"],
            "l0": vae["score"]["l0"],
            "coding_bits": vae["score"]["coding_bits"],
        }
    }
    rd_sample = all_train[:1536]
    for spec in args.sae:
        label, rest = spec.split("=", 1)
        release, sae_id = rest.split("::", 1)
        sae_obj, sdev = load_public_sae(release, sae_id)
        sae_cache[label] = (sae_obj, sdev)
        _, stats = encode_sae(sae_obj, sdev, rd_sample)
        sae_rd[label] = stats

    rows = []
    for t in tasks:
        h_tr, y_tr = get_acts(t["train"][0]), t["train"][1]
        h_te, y_te = get_acts(t["test"][0]), t["test"][1]
        h_oo, y_oo = get_acts(t["ood"][0]), t["ood"][1]

        # Dense baseline (k=None)
        auc_dense = probes.probe_task(
            (h_tr, y_tr), {"test": (h_te, y_te), "ood": (h_oo, y_oo)}, k=None
        )
        rows.append(
            {
                "task": t["name"],
                "method": "dense_probe",
                "k": 0,
                "auroc_test": auc_dense["test"],
                "auroc_ood": auc_dense["ood"],
            }
        )

        # Precompute dictionary latents once per task, then sweep k in ks
        rep_splits: dict[str, dict[str, np.ndarray]] = {
            "neuron": {"train": h_tr, "test": h_te, "ood": h_oo},
            "neuron_poles": {
                "train": probes.expand_poles(h_tr),
                "test": probes.expand_poles(h_te),
                "ood": probes.expand_poles(h_oo),
            },
            "beta_vae": {
                "train": sae.encode(vae["bundle"], h_tr),
                "test": sae.encode(vae["bundle"], h_te),
                "ood": sae.encode(vae["bundle"], h_oo),
            },
        }
        for label, (sae_obj, sdev) in sae_cache.items():
            f_tr, _ = encode_sae(sae_obj, sdev, h_tr)
            f_te, _ = encode_sae(sae_obj, sdev, h_te)
            f_oo, _ = encode_sae(sae_obj, sdev, h_oo)
            rep_splits[label] = {"train": f_tr, "test": f_te, "ood": f_oo}

        for k_val in ks:
            for rep_name, z in rep_splits.items():
                auc = probes.probe_task(
                    (z["train"], y_tr), {"test": (z["test"], y_te), "ood": (z["ood"], y_oo)}, k=k_val
                )
                rows.append(
                    {
                        "task": t["name"],
                        "method": f"{rep_name}_k{k_val}",
                        "k": k_val,
                        "auroc_test": auc["test"],
                        "auroc_ood": auc["ood"],
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "stage1_rows.csv", index=False)
    board = df.groupby("method")[["auroc_test", "auroc_ood"]].agg(["mean", "std"])
    board.to_csv(out_dir / "leaderboard.csv")

    # Write per-k findings (always comparing against dense_probe) + primary findings.csv
    for k_val in ks:
        sub = df[(df["k"] == 0) | (df["k"] == k_val)]
        fk = _paired_findings_with_effects(sub)
        fk.to_csv(out_dir / f"findings_k{k_val}.csv", index=False)
        if k_val == primary_k:
            fk.to_csv(out_dir / "findings.csv", index=False)

    meta = {
        "model": args.model,
        "layer": args.layer,
        "hook": args.hook,
        "suite": args.suite,
        "n_tasks": len(tasks),
        "n_samples": args.n_samples,
        "exclude_bos": args.exclude_bos,
        "k": primary_k,
        "ks": ks,
        "dictionaries": sae_rd,
    }
    (out_dir / "stage1_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("\nDictionary Rate-Distortion on real LLM activations:")
    print(pd.DataFrame(sae_rd).T.round(4).to_string())
    print("\nProbing leaderboard:")
    print(board.round(4))
    primary_found = pd.read_csv(out_dir / "findings.csv")
    print(f"\nPaired OOD gaps at k={primary_k} (Holm-adjusted over {len(tasks)} tasks):")
    cols = ["worse", "better", "gap", "ci_low", "ci_high", "cohens_dz", "win_rate", "verdict"]
    print(primary_found[cols].round(4).to_string(index=False))

    # Optional Weights & Biases logging (no-op unless WANDB_PROJECT is set and wandb is installed)
    if os.environ.get("WANDB_PROJECT"):
        try:
            import wandb

            run = wandb.init(
                project=os.environ["WANDB_PROJECT"],
                entity=os.environ.get("WANDB_ENTITY") or None,
                group=os.environ.get("WANDB_RUN_GROUP") or None,
                name=f"stage1-{Path(args.model).name}-L{args.layer}",
                config=meta,
                reinit="finish_previous",
            )
            flat_metrics = {}
            for method, row in board.iterrows():
                flat_metrics[f"auroc_ood/{method}"] = float(row[("auroc_ood", "mean")])
                flat_metrics[f"auroc_test/{method}"] = float(row[("auroc_test", "mean")])
            for dname, dstats in sae_rd.items():
                flat_metrics[f"rd_ev/{dname}"] = float(dstats["explained_variance"])
                flat_metrics[f"rd_l0/{dname}"] = float(dstats["l0"])
                flat_metrics[f"rd_bits/{dname}"] = float(dstats["coding_bits"])
            run.log(
                {
                    **flat_metrics,
                    "rate_distortion": wandb.Table(dataframe=pd.DataFrame(sae_rd).T.reset_index()),
                    "stage1_rows": wandb.Table(dataframe=df),
                    "findings": wandb.Table(dataframe=primary_found),
                }
            )
            run.finish()
        except Exception as e:  # noqa: BLE001 - tracking must never fail an experiment
            print(f"[wandb] skipped: {e}", flush=True)


if __name__ == "__main__":
    main()
