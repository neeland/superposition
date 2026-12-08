#!/usr/bin/env bash
# Scaled-out GPU runs on Google Colab via `google-colab-cli`, logged live to W&B / MLflow.
# Modeled on deep-actuarial-science/scripts/colab_run.sh.
#
#   scripts/colab_run.sh                        # stage1_pythia160m + stage1_gpt2 on Colab GPU
#   scripts/colab_run.sh stage1_pythia160m      # Pythia-160M L8: 16 tasks, k={1,16}, 6 SAEBench architectures (ReLU/TopK/BatchTopK/JumpReLU/Matryoshka/Gated)
#   scripts/colab_run.sh stage1_gpt2            # GPT-2 Small L8: 16 tasks, k={1,16}, dense, neurons, poles, beta-VAE, OpenAI TopK 32k/128k
#   scripts/colab_run.sh stage1_splitting       # GPT-2 Small L8 feature-splitting width sweep (768..49152)
#   scripts/colab_run.sh stage1_gemma2b         # Gemma-2-2B L12: Gemma Scope JumpReLU + SAEBench + Matryoshka (needs HF_TOKEN access)
#   scripts/colab_run.sh reference              # full Stage-0 Kedro reference run on CUDA GPU
#   scripts/colab_run.sh smoke                  # fast end-to-end Colab GPU smoke check
#
# Environment overrides (all optional):
#   COLAB_GPU=T4|L4|A100|H100|G4|cpu  (default: T4)
#   COLAB_HIGH_MEM=1                  (request high-RAM VM shape; Colab Pro/Pro+)
#   COLAB_AUTH=oauth2|adc             (default: oauth2)
#   COLAB_SESSION=<name>              (default: sup-<timestamp>)
#   COLAB_KEEP=1                      (keep the Colab VM running after exit)
#   REF_PIPELINES="toy sae probing absorption transformer"
#   WANDB_PROJECT=superposition  WANDB_ENTITY=...  WANDB_RUN_GROUP=...  WANDB_MODE=...
#   AUTO_FREEZE=1                     (run freeze_reference.py locally after a reference pass)
#
# Needs: `uv tool install google-colab-cli` (and `scripts/login.sh colab`).
# Outputs download to data/09_full_run/<group>/. PowerShell version: scripts/colab_run.ps1.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .env ]; then set -a; . ./.env; set +a; fi

if [ -z "${COLAB:-}" ]; then
  COLAB=$(command -v colab || true)
  [ -z "$COLAB" ] && [ -x "$HOME/.local/bin/colab" ] && COLAB="$HOME/.local/bin/colab"
fi
if [ -z "$COLAB" ]; then
  echo "google-colab-cli not installed: run 'uv tool install google-colab-cli'" >&2
  exit 1
fi
PY=${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}

COLAB_GPU=${COLAB_GPU:-T4}
COLAB_HIGH_MEM=${COLAB_HIGH_MEM:-0}
COLAB_AUTH=${COLAB_AUTH:-oauth2}
COLAB_KEEP=${COLAB_KEEP:-0}
AUTO_FREEZE=${AUTO_FREEZE:-0}
REF_ENV=${REF_ENV:-local}
REF_PIPELINES=${REF_PIPELINES:-toy sae probing absorption transformer}
WANDB_PROJECT=${WANDB_PROJECT:-superposition}
STAMP=$(date +%Y%m%d-%H%M)
COLAB_GPU_LC=$(printf '%s' "$COLAB_GPU" | tr '[:upper:]' '[:lower:]')
WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-colab-$COLAB_GPU_LC-$STAMP}
COLAB_SESSION=${COLAB_SESSION:-sup-$STAMP}

if [ "${1:-}" = "smoke" ]; then
  REF_ENV=smoke
  PASSES="smoke"
else
  PASSES="${*:-stage1_pythia160m stage1_gpt2}"
fi

if [ -z "${WANDB_API_KEY:-}" ] && [ "${WANDB_MODE:-}" != "offline" ] && [ "${WANDB_MODE:-}" != "disabled" ]; then
  echo "No WANDB_API_KEY in .env or environment: logging offline on Colab"
  WANDB_MODE=offline
fi

OUT="data/09_full_run/$WANDB_RUN_GROUP"
mkdir -p "$OUT"
BUNDLE=$(mktemp -t sup-repo-XXXXXX.tar.gz)
STARTED=0
cleanup() {
  rm -f "$BUNDLE"
  if [ "$STARTED" -eq 1 ] && [ "$COLAB_KEEP" != "1" ]; then
    echo "Stopping Colab session $COLAB_SESSION ..."
    "$COLAB" --auth="$COLAB_AUTH" stop -s "$COLAB_SESSION" || true
  fi
}
trap cleanup EXIT INT TERM

# Package the local checkout so unpushed branches and local fixes run verbatim on Colab.
COPYFILE_DISABLE=1 tar -czf "$BUNDLE" \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='*.egg-info' --exclude='.DS_Store' \
  pyproject.toml README.md src conf reference scripts
GIT_COMMIT=$(git describe --always --dirty 2>/dev/null || echo unknown)

echo "Colab session=$COLAB_SESSION gpu=$COLAB_GPU high_mem=$COLAB_HIGH_MEM auth=$COLAB_AUTH"
echo "W&B project=$WANDB_PROJECT group=$WANDB_RUN_GROUP mode=${WANDB_MODE:-online} passes=[$PASSES]"

NEW_ARGS=(--auth="$COLAB_AUTH" new -s "$COLAB_SESSION")
if [ "$COLAB_GPU_LC" != "cpu" ]; then NEW_ARGS+=(--gpu "$COLAB_GPU"); fi
if [ "$COLAB_HIGH_MEM" = "1" ]; then NEW_ARGS+=(--high-mem); fi

"$COLAB" "${NEW_ARGS[@]}"
STARTED=1

"$COLAB" --auth="$COLAB_AUTH" upload -s "$COLAB_SESSION" "$BUNDLE" /content/sup_repo.tar.gz

EXEC_ARGS=(
  --auth="$COLAB_AUTH" exec -s "$COLAB_SESSION" --timeout 0
  --env "COLAB_GPU=$COLAB_GPU"
  --env "COLAB_PASSES=$PASSES"
  --env "REF_ENV=$REF_ENV"
  --env "REF_PIPELINES=$REF_PIPELINES"
  --env "WANDB_PROJECT=$WANDB_PROJECT"
  --env "WANDB_RUN_GROUP=$WANDB_RUN_GROUP"
  --env "SUP_GIT_COMMIT=$GIT_COMMIT"
)
[ -n "${HF_TOKEN:-}" ]       && EXEC_ARGS+=(--env "HF_TOKEN=$HF_TOKEN")
[ -n "${WANDB_API_KEY:-}" ]  && EXEC_ARGS+=(--env "WANDB_API_KEY=$WANDB_API_KEY")
[ -n "${WANDB_BASE_URL:-}" ] && EXEC_ARGS+=(--env "WANDB_BASE_URL=$WANDB_BASE_URL")
[ -n "${WANDB_ENTITY:-}" ]   && EXEC_ARGS+=(--env "WANDB_ENTITY=$WANDB_ENTITY")
[ -n "${WANDB_MODE:-}" ]     && EXEC_ARGS+=(--env "WANDB_MODE=$WANDB_MODE")
[ -n "${WANDB_TAGS:-}" ]     && EXEC_ARGS+=(--env "WANDB_TAGS=$WANDB_TAGS")

"$COLAB" "${EXEC_ARGS[@]}" -f scripts/_colab_remote.py

echo "Downloading outputs -> $OUT"
"$COLAB" --auth="$COLAB_AUTH" download -s "$COLAB_SESSION" /content/sup_outputs.tar.gz "$OUT/sup_outputs.tar.gz"
tar -xzf "$OUT/sup_outputs.tar.gz" -C "$OUT" && rm -f "$OUT/sup_outputs.tar.gz"

if [ -d "$OUT/reference" ] && { [ "$REF_ENV" = local ] || [ "$REF_ENV" = base ]; }; then
  rm -rf data/08_reporting && cp -R "$OUT/reference" data/08_reporting
  if [ "$AUTO_FREEZE" = "1" ]; then
    "$PY" scripts/freeze_reference.py
  else
    echo "Reference reports copied to data/08_reporting; freeze with: $PY scripts/freeze_reference.py"
  fi
fi
echo "Done. Reports: $OUT | W&B group: $WANDB_RUN_GROUP (project $WANDB_PROJECT)"
