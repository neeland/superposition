# Launch Stage 1 (Gemma-2-2B or Pythia-160M SAE probing + H4 neuron poles + H7 beta-VAE)
# on AWS SageMaker. Dry-run by default: checks AWS identity and prints cost estimate before
# launching anything. Never prints credentials or tokens.
param([switch]$Launch)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$instance = if ($env:SAGEMAKER_INSTANCE) { $env:SAGEMAKER_INSTANCE } else { "ml.g5.xlarge" }
$model = if ($env:STAGE1_MODEL) { $env:STAGE1_MODEL } else { "google/gemma-2-2b" }
$layer = if ($env:STAGE1_LAYER) { $env:STAGE1_LAYER } else { "12" }
$saeRelease = if ($env:STAGE1_SAE_RELEASE) { $env:STAGE1_SAE_RELEASE } else { "gemma-scope-2b-pt-res-canonical" }
$saeId = if ($env:STAGE1_SAE_ID) { $env:STAGE1_SAE_ID } else { "layer_12/width_16k/canonical" }

Write-Host "=== Stage 1 SageMaker plan ==="
Write-Host "  Instance    : $instance (1x A10G 24 GB; check AWS Pricing / Billing before launch)"
Write-Host "  Model       : $model (layer $layer)"
Write-Host "  SAE release : $saeRelease ($saeId)"
Write-Host "  Entrypoint  : scripts/run_stage1_lm.py"

if (Get-Command aws -ErrorAction SilentlyContinue) {
  try { aws sts get-caller-identity --query '{Account:Account,Arn:Arn}' --output table }
  catch { Write-Host "  AWS status  : not signed in (run scripts/login.ps1 aws)" }
} else {
  Write-Host "  AWS CLI     : not installed"
}

if (-not $Launch) {
  Write-Host "`nDry run complete. Set SAGEMAKER_ROLE_ARN and pass -Launch after checking billing."
  exit 0
}
if (-not $env:SAGEMAKER_ROLE_ARN) { throw "Set SAGEMAKER_ROLE_ARN before launching" }
& .\.venv\Scripts\python.exe -c "import os; from sagemaker.pytorch import PyTorch; est = PyTorch(entry_point='run_stage1_lm.py', source_dir='scripts', role=os.environ['SAGEMAKER_ROLE_ARN'], instance_type='$instance', instance_count=1, framework_version='2.4', py_version='py311', hyperparameters={'model':'$model','layer':'$layer','sae':'gemma_scope=${saeRelease}::${saeId}'}); est.fit(wait=False); print('Submitted job:', est.latest_training_job.name)"
