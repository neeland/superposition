#!/usr/bin/env bash
# Log in to the systems the work runs on, from .env where a token exists. Never prints a key.
#   scripts/login.sh hf      Hugging Face Hub (HF_TOKEN): publishing and gated models (Gemma)
#   scripts/login.sh colab   Google Colab CLI (`google-colab-cli`, oauth2 / adc)
#   scripts/login.sh aws     AWS (stages 1-4): opens the browser sign-in, then shows who you are
#   scripts/login.sh wandb   Weights & Biases (WANDB_API_KEY), optional
# PowerShell version: scripts/login.ps1.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && . .venv/bin/activate
set -a; [ -f .env ] && . ./.env; set +a
case "${1:-}" in
  hf)    hf auth login --token "$HF_TOKEN" >/dev/null && hf auth whoami ;;
  colab)
    COLAB=$(command -v colab || true)
    [ -z "$COLAB" ] && [ -x "$HOME/.local/bin/colab" ] && COLAB="$HOME/.local/bin/colab"
    [ -n "$COLAB" ] || { echo "install first: uv tool install google-colab-cli" >&2; exit 1; }
    "$COLAB" --auth="${COLAB_AUTH:-oauth2}" sessions >/dev/null && echo "colab: logged in"
    ;;
  aws)   aws login && aws sts get-caller-identity --query Arn --output text ;;
  wandb) wandb login "$WANDB_API_KEY" >/dev/null && echo "wandb: logged in" ;;
  *)     echo "usage: scripts/login.sh hf|colab|aws|wandb"; exit 2 ;;
esac
