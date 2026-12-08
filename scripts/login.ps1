# Log in to Hugging Face, AWS or W&B from .env (see login.sh). Never prints a key.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (Test-Path .venv/Scripts/Activate.ps1) { . .venv/Scripts/Activate.ps1 }
if (Test-Path .env) {
  Get-Content .env | Where-Object { $_ -match '^\s*[^#].*=' } | ForEach-Object {
    $k, $v = $_ -split '=', 2; Set-Item "env:$($k.Trim())" $v.Trim()
  }
}
switch ($args[0]) {
  "hf"    { hf auth login --token $env:HF_TOKEN | Out-Null; hf auth whoami }
  "colab" { colab --auth=oauth2 sessions | Out-Null; Write-Host "colab: logged in" }
  "aws"   { aws login; aws sts get-caller-identity --query Arn --output text }
  "wandb" { wandb login $env:WANDB_API_KEY | Out-Null; Write-Host "wandb: logged in" }
  default { Write-Host "usage: scripts/login.ps1 hf|colab|aws|wandb"; exit 2 }
}
