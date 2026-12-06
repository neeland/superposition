# Run every repository quality gate in one command (lint, format, tests, transparent PNGs,
# folder READMEs, markdown links, and click-through citations).
# Bash version: scripts/check.sh.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$py = if (Test-Path ".venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }
$ruff = if (Test-Path ".venv\Scripts\ruff.exe") { ".\.venv\Scripts\ruff.exe" } else { "ruff" }
$pytest = if (Test-Path ".venv\Scripts\pytest.exe") { ".\.venv\Scripts\pytest.exe" } else { "pytest" }

Write-Host "==> ruff check & format"
& $ruff check .
& $ruff format --check src tests

Write-Host "==> pytest (includes reference agreement & transparent PNG check)"
& $pytest -q

Write-Host "==> folder READMEs"
& $py scripts/check_readmes.py

Write-Host "==> markdown links"
& $py scripts/check_links.py

Write-Host "==> click-through citations"
& $py scripts/link_citations.py --check

Write-Host "All checks passed."
