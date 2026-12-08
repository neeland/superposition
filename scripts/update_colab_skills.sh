#!/usr/bin/env bash
# Vendor the official Google Colab CLI skill (`colab-operator`) from the installed
# `google-colab-cli` package (https://github.com/googlecolab/google-colab-cli, Apache-2.0).
# Review the diff before committing: skills are instructions your agent follows.
# PowerShell version: scripts/update_colab_skills.ps1.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -z "${COLAB:-}" ]; then
  COLAB=$(command -v colab || true)
  [ -z "$COLAB" ] && [ -x "$HOME/.local/bin/colab" ] && COLAB="$HOME/.local/bin/colab"
fi
if [ -z "$COLAB" ]; then
  echo "google-colab-cli not installed: run 'uv tool install google-colab-cli'" >&2
  exit 1
fi
ver=$("$COLAB" version | head -n 1)
dest=".claude/skills/colab-operator"
mkdir -p "$dest"
"$COLAB" skill > "$dest/SKILL.md"
printf 'Vendored from google-colab-cli (%s, https://github.com/googlecolab/google-colab-cli, Apache-2.0).\nRe-vendor with scripts/update_colab_skills.sh.\n' "$ver" > "$dest/SOURCE"
git --no-pager diff --stat -- "$dest"
