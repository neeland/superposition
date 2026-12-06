#!/usr/bin/env bash
# Launch Stage 1 (Gemma-2-2B or Pythia-160M SAE probing + H4 neuron poles + H7 beta-VAE)
# on AWS SageMaker. Dry-run by default: checks AWS identity and prints cost estimate before
# launching anything. Never prints credentials or tokens.
#
# Usage:
#   scripts/sagemaker_stage1.sh                 # dry run: verify AWS identity + cost estimate
#   scripts/sagemaker_stage1.sh --launch        # submit SageMaker job (requires SAGEMAKER_ROLE_ARN)
# PowerShell version: scripts/sagemaker_stage1.ps1.
set -euo pipefail
cd "$(dirname "$0")/.."

INSTANCE="${SAGEMAKER_INSTANCE:-ml.g5.xlarge}"   # 1x NVIDIA A10G (24 GB VRAM)
MODEL="${STAGE1_MODEL:-google/gemma-2-2b}"
LAYER="${STAGE1_LAYER:-12}"
SAE_RELEASE="${STAGE1_SAE_RELEASE:-gemma-scope-2b-pt-res-canonical}"
SAE_ID="${STAGE1_SAE_ID:-layer_12/width_16k/canonical}"

echo "=== Stage 1 SageMaker plan ==="
echo "  Instance    : $INSTANCE (1x A10G 24 GB; check AWS Pricing / Billing before launch)"
echo "  Model       : $MODEL (layer $LAYER)"
echo "  SAE release : $SAE_RELEASE ($SAE_ID)"
echo "  Entrypoint  : scripts/run_stage1_lm.py"

if command -v aws >/dev/null 2>&1; then
  aws sts get-caller-identity --query '{Account:Account,Arn:Arn}' --output table 2>/dev/null \
    || echo "  AWS status  : not signed in (run scripts/login.sh aws or configure AWS_PROFILE)"
else
  echo "  AWS CLI     : not installed"
fi

if [ "${1:-}" != "--launch" ]; then
  echo ""
  echo "Dry run complete. To launch after verifying quota & billing:"
  echo "  export SAGEMAKER_ROLE_ARN=arn:aws:iam::<account>:role/<SageMakerExecutionRole>"
  echo "  scripts/sagemaker_stage1.sh --launch"
  exit 0
fi

: "${SAGEMAKER_ROLE_ARN:?Set SAGEMAKER_ROLE_ARN before launching}"
.venv/bin/python -c "
import os, sagemaker
from sagemaker.pytorch import PyTorch
est = PyTorch(
    entry_point='run_stage1_lm.py',
    source_dir='scripts',
    role=os.environ['SAGEMAKER_ROLE_ARN'],
    instance_type=os.environ.get('SAGEMAKER_INSTANCE', 'ml.g5.xlarge'),
    instance_count=1,
    framework_version='2.4',
    py_version='py311',
    hyperparameters={
        'model': os.environ.get('STAGE1_MODEL', 'google/gemma-2-2b'),
        'layer': os.environ.get('STAGE1_LAYER', '12'),
        'sae': f\"gemma_scope={os.environ.get('STAGE1_SAE_RELEASE', 'gemma-scope-2b-pt-res-canonical')}::{os.environ.get('STAGE1_SAE_ID', 'layer_12/width_16k/canonical')}\",
    },
)
est.fit(wait=False)
print('Submitted job:', est.latest_training_job.name)
"
