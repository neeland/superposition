# The reference run, end to end (see full_run.sh): kedro run, freeze, rebuild the report.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (Test-Path .venv/Scripts/Activate.ps1) { . .venv/Scripts/Activate.ps1 }
New-Item -ItemType Directory -Force logs | Out-Null
if (-not $env:MLFLOW_RUN_NAME) { $env:MLFLOW_RUN_NAME = "reference" }
kedro run 2>&1 | Tee-Object logs/reference_run.log
python scripts/freeze_reference.py
python scripts/build_docs.py
Write-Host "Review: git diff reference/ lessons/ README.md ; publish: python scripts/push_to_hub.py --push"
