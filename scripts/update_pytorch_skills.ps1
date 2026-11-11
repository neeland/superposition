# PowerShell twin of update_pytorch_skills.sh: re-vendor PyTorch's agent skills.
. "$PSScriptRoot/_skills.ps1"
$repo = Get-Repo "meta-pytorch/skills"
foreach ($s in "profile-model", "analyze-memory-snapshot", "debug-graph-breaks") { Copy-Skill $repo "skills/$s" }
Remove-Item -Recurse -Force $repo
git --no-pager status --short -- .claude/skills
