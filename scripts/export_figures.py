#!/usr/bin/env python3
"""Copy the figures the lessons use from the latest pipeline run into lessons/figures/.

Run after a reference run (`kedro run`) so slides always show real, reproducible output.
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "data" / "08_reporting"
OUT = ROOT / "lessons" / "figures"

FIGURES = {
    "01-wtw-dense.png": "toy/dense/figures/wtw.png",
    "01-wtw-sparse.png": "toy/sparse/figures/wtw.png",
    "01-wtw-correlated.png": "toy/correlated/figures/wtw.png",
    "01-geometry-sparse.png": "toy/sparse/figures/geometry.png",
    "01-represented.png": "toy/comparison/represented.png",
    "02-recovery.png": "sae/comparison/recovery.png",
    "02-gaps.png": "sae/comparison/gaps.png",
    "03-auroc.png": "probe/comparison/auroc.png",
    "03-gaps.png": "probe/comparison/gaps.png",
    "04-grokking.png": "tx/grok/figures/grokking.png",
    "04-accuracy.png": "tx/grok/figures/accuracy.png",
    "04-spectrum.png": "tx/grok/figures/spectrum.png",
    "04-units.png": "tx/grok/figures/units.png",
    "04-no-decay.png": "tx/no_decay/figures/grokking.png",
    "04-clean-neurons.png": "tx/comparison/clean_neurons.png",
    "05-rate-distortion.png": "sae/comparison/rate_distortion.png",
    "05-seed-stability.png": "sae/comparison/seed_stability.png",
    "05-absorption.png": "abs/comparison/absorption.png",
    "05-absorption-gaps.png": "abs/comparison/gaps.png",
}


def main(pipelines: list[str] | None = None) -> None:
    """Copy the figures of the given report folders (default: all of them)."""
    OUT.mkdir(parents=True, exist_ok=True)
    missing = []
    wanted = {d: s for d, s in FIGURES.items() if not pipelines or s.split("/")[0] in pipelines}
    for dst, src in wanted.items():
        s = R / src
        if s.exists():
            shutil.copy2(s, OUT / dst)
        else:
            missing.append(src)
    print(f"Copied {len(wanted) - len(missing)} figures to {OUT}")
    for m in missing:
        print("missing (run the pipeline first):", m)


if __name__ == "__main__":
    main()
