#!/usr/bin/env python3
"""Freeze the latest reference run into reference/ (committed), the single source of every
number in the lessons, the README and the notebooks' "reference run" columns.

    kedro run                                # the reference setup (conf/base), every pipeline
    python3 scripts/freeze_reference.py      # data/08_reporting -> reference/, then the
                                             # lesson figures (export_figures.py) and every
                                             # number in the lessons and README (fill_results.py)
    python3 scripts/freeze_reference.py tx   # only these report folders (toy sae probe tx):
                                             # replaces their rows, keeps the others

Refuses to freeze a run that is not the reference setup (a benchmark reports SKIPPED).

  metrics.csv           every metric of every model (metrics.json)
  reconciliation.csv    paper value, this repo's value, tolerance, PASS/FAIL, source
  <pipeline>_findings.csv   which gaps are real; where the published run falls among our seeds
  environment.json      date, commit, device and package versions of the freeze
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import date
from importlib import metadata
from pathlib import Path

import pandas as pd

from superposition.models.torch_utils import device

ROOT = Path(__file__).resolve().parent.parent
REPORT, OUT = ROOT / "data" / "08_reporting", ROOT / "reference"
PIPELINES = ["toy", "sae", "probe", "abs", "tx"]  # folders of data/08_reporting
PACKAGES = ["superposition", "kedro", "torch", "numpy", "pandas", "scikit-learn", "scipy"]


def main(pipelines: list[str]) -> int:
    rec, rows = [], []
    for p in pipelines:
        for mfile in sorted((REPORT / p).glob("*/metrics.json")):
            model = mfile.parent.name
            for k, v in json.loads(mfile.read_text()).items():
                rows.append({"pipeline": p, "model": model, "metric": k, "value": v})
            part = pd.read_csv(mfile.parent / "reconciliation.csv")
            if len(part):  # empty when the model has no published benchmark
                rec.append(part.assign(pipeline=p))
    columns = ["pipeline", "model", "metric", "expected", "actual", "difference", "tolerance",
               "status", "source"]  # fmt: skip
    rec = pd.concat(rec, ignore_index=True)[columns] if rec else pd.DataFrame(columns=columns)
    skipped = rec[~rec.status.isin(["PASS", "FAIL"])]  # models without a benchmark have no rows
    if len(skipped):
        print("Not the reference setup, nothing frozen:")
        print(skipped[["pipeline", "model", "metric", "status"]].to_string(index=False))
        return 1
    OUT.mkdir(exist_ok=True)
    for name, new in (("metrics.csv", pd.DataFrame(rows)), ("reconciliation.csv", rec)):
        old = pd.read_csv(OUT / name) if (OUT / name).exists() else new.iloc[:0]
        kept = old[~old.pipeline.isin(pipelines)]  # other pipelines' rows stay as frozen
        frames = [f for f in (kept, new) if len(f)]
        (pd.concat(frames, ignore_index=True) if frames else new).to_csv(OUT / name, index=False)
    for p in pipelines:
        pd.read_csv(REPORT / p / "findings.csv").to_csv(OUT / f"{p}_findings.csv", index=False)
    rec = pd.read_csv(OUT / "reconciliation.csv")
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    env = {
        "frozen": date.today().isoformat(),
        "commit": commit,
        "device": os.environ.get("SUP_DEVICE")
        or f"{device()} (transformer), {device(small=True)} (toy models, SAEs)",
        "version": metadata.version("superposition"),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "pipelines": sorted(pd.read_csv(OUT / "metrics.csv").pipeline.unique()),
        "packages": {p: metadata.version(p) for p in PACKAGES},
    }
    (OUT / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    print(rec.status.value_counts().to_string())
    print("frozen to", OUT.relative_to(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))
    import export_figures
    import fill_results

    export_figures.main(pipelines)
    return fill_results.main()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or PIPELINES))
