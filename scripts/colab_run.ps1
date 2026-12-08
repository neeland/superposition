# PowerShell twin of colab_run.sh: scaled-out GPU runs on Google Colab via `google-colab-cli`.
#   scripts/colab_run.ps1                        # stage1_gpt2 + stage1_splitting on Colab GPU
#   scripts/colab_run.ps1 stage1_gpt2            # GPT-2 Small L8 probing + OpenAI TopK 32k/128k
#   scripts/colab_run.ps1 stage1_splitting       # GPT-2 Small L8 feature-splitting width sweep
#   scripts/colab_run.ps1 stage1_gemma2b         # Gemma-2-2B L12 (requires HF_TOKEN Gemma access)
#   scripts/colab_run.ps1 reference              # full Stage-0 reference pass on CUDA GPU
#   scripts/colab_run.ps1 smoke                  # quick Colab GPU smoke check
param([string[]]$Passes = @("stage1_gpt2", "stage1_splitting"))
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (Test-Path .env) {
    Get-Content .env | Where-Object { $_ -match '^\s*[^#].*=' } | ForEach-Object {
        $k, $v = $_ -split '=', 2; Set-Item "env:$($k.Trim())" $v.Trim()
    }
}
$colab = (Get-Command colab -ErrorAction SilentlyContinue).Source
if (-not $colab) { throw "google-colab-cli not installed: run 'uv tool install google-colab-cli'" }
$py = if (Test-Path .venv/Scripts/python.exe) { ".venv/Scripts/python.exe" }
      elseif (Test-Path .venv/bin/python) { ".venv/bin/python" } else { "python" }
function Default([string]$name, [string]$value) {
    if (-not [Environment]::GetEnvironmentVariable($name)) { Set-Item "env:$name" $value }
}

$stamp = Get-Date -Format yyyyMMdd-HHmm
Default COLAB_GPU "T4"
Default COLAB_HIGH_MEM "0"
Default COLAB_AUTH "oauth2"
Default COLAB_KEEP "0"
Default AUTO_FREEZE "0"
Default REF_ENV "local"
Default REF_PIPELINES "toy sae probing absorption transformer"
Default WANDB_PROJECT "superposition"
Default WANDB_RUN_GROUP "colab-$($env:COLAB_GPU.ToLower())-$stamp"
Default COLAB_SESSION "sup-$stamp"

if ($Passes.Count -eq 1 -and $Passes[0] -eq "smoke") {
    $env:REF_ENV = "smoke"; $Passes = @("smoke")
}
if (-not $env:WANDB_API_KEY -and $env:WANDB_MODE -notin @("offline", "disabled")) {
    $env:WANDB_MODE = "offline"
}

$out = "data/09_full_run/$env:WANDB_RUN_GROUP"
New-Item -ItemType Directory -Force $out | Out-Null
$bundle = Join-Path ([IO.Path]::GetTempPath()) "sup-repo-$stamp.tar.gz"
$started = $false

try {
    & tar -czf $bundle --exclude=__pycache__ --exclude=*.pyc --exclude=*.egg-info `
        pyproject.toml README.md src conf reference scripts
    if ($LASTEXITCODE) { throw "Failed to pack repo bundle" }
    $gitCommit = (& git describe --always --dirty 2>$null)
    if (-not $gitCommit) { $gitCommit = "unknown" }

    $newArgs = @("--auth=$env:COLAB_AUTH", "new", "-s", $env:COLAB_SESSION)
    if ($env:COLAB_GPU.ToLower() -ne "cpu") { $newArgs += @("--gpu", $env:COLAB_GPU) }
    if ($env:COLAB_HIGH_MEM -eq "1") { $newArgs += "--high-mem" }
    & $colab @newArgs
    if ($LASTEXITCODE) { throw "colab new failed" }
    $started = $true

    & $colab "--auth=$env:COLAB_AUTH" upload -s $env:COLAB_SESSION $bundle /content/sup_repo.tar.gz
    if ($LASTEXITCODE) { throw "colab upload failed" }

    $execArgs = @(
        "--auth=$env:COLAB_AUTH", "exec", "-s", $env:COLAB_SESSION, "--timeout", "0",
        "--env", "COLAB_GPU=$env:COLAB_GPU",
        "--env", "COLAB_PASSES=$($Passes -join ' ')",
        "--env", "REF_ENV=$env:REF_ENV",
        "--env", "REF_PIPELINES=$env:REF_PIPELINES",
        "--env", "WANDB_PROJECT=$env:WANDB_PROJECT",
        "--env", "WANDB_RUN_GROUP=$env:WANDB_RUN_GROUP",
        "--env", "SUP_GIT_COMMIT=$gitCommit"
    )
    foreach ($k in "HF_TOKEN", "WANDB_API_KEY", "WANDB_BASE_URL", "WANDB_ENTITY", "WANDB_MODE", "WANDB_TAGS") {
        $v = [Environment]::GetEnvironmentVariable($k)
        if ($v) { $execArgs += @("--env", "$k=$v") }
    }
    & $colab @execArgs -f scripts/_colab_remote.py
    if ($LASTEXITCODE) { throw "colab exec failed" }

    $dl = Join-Path $out "sup_outputs.tar.gz"
    & $colab "--auth=$env:COLAB_AUTH" download -s $env:COLAB_SESSION /content/sup_outputs.tar.gz $dl
    if ($LASTEXITCODE) { throw "colab download failed" }
    & tar -xzf $dl -C $out
    Remove-Item -Force $dl
    "Done. Reports: $out | W&B group: $env:WANDB_RUN_GROUP (project $env:WANDB_PROJECT)"
} finally {
    if (Test-Path $bundle) { Remove-Item -Force $bundle }
    if ($started -and $env:COLAB_KEEP -ne "1") {
        & $colab "--auth=$env:COLAB_AUTH" stop -s $env:COLAB_SESSION
    }
}
