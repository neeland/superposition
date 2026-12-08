#!/usr/bin/env python3
"""Remote driver executed inside a Google Colab VM by `scripts/colab_run.sh` / `.ps1`.

Unpacks `/content/sup_repo.tar.gz`, installs project dependencies while preserving Colab's
CUDA-enabled PyTorch, runs the requested passes (`stage1_gpt2`, `stage1_splitting`,
`stage1_gemma2b`, `reference`, `smoke`), and packs all reports and logs into
`/content/sup_outputs.tar.gz`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK = Path("/content/superposition")
BUNDLE = Path("/content/sup_repo.tar.gz")
OUT_ARCHIVE = Path("/content/sup_outputs.tar.gz")


def run_cmd(cmd: list[str], cwd: Path | None = None, log_file: Path | None = None) -> None:
    """Run a command, streaming output live (and teeing to `log_file` when given)."""
    print("+", " ".join(cmd), flush=True)
    if log_file is None:
        subprocess.run(cmd, cwd=cwd, check=True)
        return
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            fh.write(line)
        rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"FAILED (exit {rc}): {' '.join(cmd)}")


def unpack_repo() -> None:
    if not BUNDLE.exists():
        raise SystemExit(f"Missing uploaded repo bundle: {BUNDLE}")
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    with tarfile.open(BUNDLE, "r:gz") as tf:
        tf.extractall(WORK, filter="data")
    print(f"Unpacked {BUNDLE} -> {WORK}", flush=True)


def install_deps(need_lm: bool) -> str:
    """Install superposition + optional LM/W&B extras without replacing Colab's CUDA PyTorch."""
    import torch

    had_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if had_cuda else "cpu"
    print(f"Pre-install torch={torch.__version__} cuda={had_cuda} device={gpu_name}", flush=True)
    uv = shutil.which("uv")
    # Install editable package without upgrading torch (keeps Colab's CUDA build intact)
    pkgs = ["-e", "."]
    if need_lm:
        pkgs += ["sae-lens>=5", "datasets>=3", "transformers>=4.45"]
    if os.environ.get("WANDB_PROJECT") or os.environ.get("WANDB_API_KEY"):
        pkgs += ["wandb"]
    if uv:
        run_cmd([uv, "pip", "install", "--system", "--no-build-isolation", *pkgs], cwd=WORK)
    else:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", *pkgs], cwd=WORK)
    if had_cuda:
        check = subprocess.run(
            [sys.executable, "-c", "import torch, sys; sys.exit(not torch.cuda.is_available())"]
        )
        if check.returncode != 0:
            raise SystemExit("CUDA became unavailable after install")
    return gpu_name


def run_stage1(name: str, args: list[str], out_dir: Path) -> None:
    t0 = time.monotonic()
    dest = out_dir / name
    dest.mkdir(parents=True, exist_ok=True)
    print(f"== {name}", flush=True)
    run_cmd(
        [sys.executable, "scripts/run_stage1_lm.py", "--out-dir", str(dest), *args],
        cwd=WORK,
        log_file=out_dir / f"{name}.log",
    )
    print(f"   done in {(time.monotonic() - t0) / 60:.1f} min", flush=True)


def _run_pass(p: str, out_dir: Path) -> None:
    if p == "stage1_pythia160m":
        # Pythia-160M-deduped L8 resid_post across 16 real NLP tasks, k in {1, 16}:
        # Dense vs Neurons vs Both-Poles (H4) vs beta-VAE (H7) vs ALL 6 matched-L0 (16k)
        # SAEBench architectures (Standard ReLU, TopK, BatchTopK, JumpReLU, Matryoshka, Gated)!
        repo = "hf://adamkarvonen/saebench_pythia-160m-deduped_width-2pow14_date-0108"
        run_stage1(
            "stage1_pythia160m",
            [
                "--model", "EleutherAI/pythia-160m-deduped",
                "--layer", "8",
                "--hook", "resid_post",
                "--suite", "full",
                "--n-samples", "512",
                "--ks", "1,16",
                "--exclude-bos",
                "--sae", f"saebench_relu={repo}::Standard_pythia-160m-deduped__0108/resid_post_layer_8/trainer_2",
                "--sae", f"saebench_topk={repo}::TopK_pythia-160m-deduped__0108/resid_post_layer_8/trainer_2",
                "--sae", f"saebench_batch_topk={repo}::BatchTopK_pythia-160m-deduped__0108/resid_post_layer_8/trainer_2",
                "--sae", f"saebench_jumprelu={repo}::JumpRelu_pythia-160m-deduped__0108/resid_post_layer_8/trainer_2",
                "--sae", f"saebench_matryoshka={repo}::MatryoshkaBatchTopK_pythia-160m-deduped__0108/resid_post_layer_8/trainer_2",
                "--sae", f"saebench_gated={repo}::GatedSAE_pythia-160m-deduped__0108/resid_post_layer_8/trainer_2",
            ],
            out_dir,
        )
    elif p == "stage1_gpt2":
        # GPT-2 Small L8 resid_post across 16 real NLP tasks, k in {1, 16}:
        # Dense vs Neurons vs Both-Poles (H4) vs beta-VAE (H7) vs OpenAI TopK 32k & 128k
        run_stage1(
            "stage1_gpt2",
            [
                "--model", "openai-community/gpt2",
                "--layer", "8",
                "--hook", "resid_post",
                "--suite", "full",
                "--n-samples", "512",
                "--ks", "1,16",
                "--exclude-bos",
                "--sae", "openai_topk_32k=gpt2-small-resid-post-v5-32k::blocks.8.hook_resid_post",
                "--sae", "openai_topk_128k=gpt2-small-resid-post-v5-128k::blocks.8.hook_resid_post",
            ],
            out_dir,
        )
    elif p == "stage1_splitting":
        run_stage1(
            "stage1_splitting",
            [
                "--model", "openai-community/gpt2",
                "--layer", "8",
                "--hook", "resid_pre",
                "--n-samples", "512",
                "--k", "16",
                "--sae", "relu_768=gpt2-small-res-jb-feature-splitting::blocks.8.hook_resid_pre_768",
                "--sae", "relu_3072=gpt2-small-res-jb-feature-splitting::blocks.8.hook_resid_pre_3072",
                "--sae", "relu_12288=gpt2-small-res-jb-feature-splitting::blocks.8.hook_resid_pre_12288",
                "--sae", "relu_24576=gpt2-small-res-jb::blocks.8.hook_resid_pre",
                "--sae", "relu_49152=gpt2-small-res-jb-feature-splitting::blocks.8.hook_resid_pre_49152",
            ],
            out_dir,
        )
    elif p == "stage1_gemma2b":
        run_stage1(
            "stage1_gemma2b",
            [
                "--model", "google/gemma-2-2b",
                "--layer", "12",
                "--hook", "resid_post",
                "--n-samples", "512",
                "--k", "16",
                "--sae", "gemma_scope_jumprelu=gemma-scope-2b-pt-res-canonical::layer_12/width_16k/canonical",
                "--sae", "saebench_topk_16k=sae_bench_gemma-2-2b_topk_width-2pow14_date-1109::blocks.12.hook_resid_post__trainer_0",
                "--sae", "saebench_relu_16k=sae_bench_gemma-2-2b_vanilla_width-2pow14_date-1109::blocks.12.hook_resid_post__trainer_0",
                "--sae", "matryoshka_32k=gemma-2-2b-res-matryoshka-dc::blocks.12.hook_resid_post",
            ],
            out_dir,
        )
    elif p in ("reference", "smoke"):
        env_name = "smoke" if p == "smoke" else os.environ.get("REF_ENV", "local")
        pipes = os.environ.get("REF_PIPELINES", "toy sae probing absorption transformer").split()
        for pipe in pipes:
            run_cmd(
                [sys.executable, "-m", "kedro", "run", "--env", env_name, "--pipelines", pipe],
                cwd=WORK,
                log_file=out_dir / f"{env_name}-{pipe}.log",
            )
        dest = out_dir / p
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(WORK / "data" / "08_reporting", dest)
    else:
        raise SystemExit(f"Unknown pass: {p}")


def main() -> None:
    unpack_repo()
    passes = os.environ.get("COLAB_PASSES", "stage1_pythia160m stage1_gpt2").split()
    need_lm = any(p.startswith("stage1_") for p in passes)
    gpu_name = install_deps(need_lm=need_lm)
    want_gpu = os.environ.get("COLAB_GPU", "T4").lower() != "cpu"
    os.environ["SUP_DEVICE"] = "cuda" if want_gpu and gpu_name != "cpu" else "cpu"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

    group = os.environ.get("WANDB_RUN_GROUP", "colab")
    out_dir = WORK / "data" / "09_full_run" / group
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={os.environ['SUP_DEVICE']} ({gpu_name}) passes={passes}", flush=True)

    try:
        for p in passes:
            _run_pass(p, out_dir)
    finally:
        with tarfile.open(OUT_ARCHIVE, "w:gz") as tf:
            tf.add(out_dir, arcname=".")
            mlflow_db = WORK / "mlflow.db"
            if mlflow_db.exists():
                tf.add(mlflow_db, arcname="mlflow.db")
        print(f"Packed outputs -> {OUT_ARCHIVE} ({OUT_ARCHIVE.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
