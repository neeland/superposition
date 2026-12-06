# Re-vendor Jane Street agent skills (https://github.com/janestreet/agent_skills)
# into .claude/skills/, pinned in git.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$repo = "janestreet/agent_skills"
$paths = @("socratic-tutor")
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ([System.Guid]::NewGuid())
git clone -q --depth 1 --filter=blob:none --sparse "https://github.com/$repo" $tmp
git -C $tmp sparse-checkout set --no-cone "/LICENSE.md" @($paths) | Out-Null
foreach ($path in $paths) {
  $name = Split-Path $path -Leaf
  Remove-Item -Recurse -Force ".claude/skills/$name" -ErrorAction SilentlyContinue
  Copy-Item -Recurse (Join-Path $tmp $path) ".claude/skills/$name"
  Copy-Item (Join-Path $tmp "LICENSE.md") ".claude/skills/$name/LICENSE"
  Set-Content ".claude/skills/$name/SOURCE" $repo
}
Remove-Item -Recurse -Force $tmp
git --no-pager status --short -- .claude/skills
