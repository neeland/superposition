#!/usr/bin/env bash
# The reference run, end to end: every pipeline at the reference setup (conf/base), then
# freeze it into reference/ (which also exports figures and fills the lessons and README),
# then rebuild the report. Trains on CUDA, else Apple MPS, else the CPU (SUP_DEVICE overrides).
# PowerShell version: scripts/full_run.ps1.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && . .venv/bin/activate
mkdir -p logs
MLFLOW_RUN_NAME="${MLFLOW_RUN_NAME:-reference}" kedro run 2>&1 | tee logs/reference_run.log
python3 scripts/freeze_reference.py
python3 scripts/build_docs.py
echo "Review: git diff reference/ lessons/ README.md ; publish: python3 scripts/push_to_hub.py --push"
