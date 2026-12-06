#!/usr/bin/env bash
# Run every repository quality gate in one command (lint, format, tests, transparent PNGs,
# folder READMEs, markdown links, and click-through citations).
# PowerShell version: scripts/check.ps1.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && . .venv/bin/activate

echo "==> ruff check & format"
ruff check .
ruff format --check src tests

echo "==> pytest (includes reference agreement & transparent PNG check)"
pytest -q

echo "==> folder READMEs"
python3 scripts/check_readmes.py

echo "==> markdown links"
python3 scripts/check_links.py

echo "==> click-through citations"
python3 scripts/link_citations.py --check

echo "All checks passed."
