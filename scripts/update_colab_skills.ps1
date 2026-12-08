# PowerShell twin of update_colab_skills.sh: vendor the official `colab-operator` skill
# from the installed `google-colab-cli` package.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$colab = (Get-Command colab -ErrorAction SilentlyContinue).Source
if (-not $colab) { throw "google-colab-cli not installed: run 'uv tool install google-colab-cli'" }
$ver = (& $colab version | Select-Object -First 1)
$dest = ".claude/skills/colab-operator"
New-Item -ItemType Directory -Force $dest | Out-Null
& $colab skill | Set-Content -Encoding utf8 "$dest/SKILL.md"
"Vendored from google-colab-cli ($ver, https://github.com/googlecolab/google-colab-cli, Apache-2.0).`nRe-vendor with scripts/update_colab_skills.sh.`n" |
    Set-Content -NoNewline -Encoding utf8 "$dest/SOURCE"
git --no-pager diff --stat -- $dest
