# Re-vendor the Orchestra and K-Dense research skills into .claude/skills/
# (see update_research_skills.sh for what each collection provides).
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$sets = @(
  @{ repo = "Orchestra-Research/AI-research-SKILLs"; licence = "LICENSE"; paths = @(
      "0-autoresearch-skill", "04-mechanistic-interpretability/transformer-lens",
      "04-mechanistic-interpretability/saelens", "04-mechanistic-interpretability/nnsight",
      "04-mechanistic-interpretability/pyvene", "20-ml-paper-writing/ml-paper-writing",
      "21-research-ideation/brainstorming-research-ideas",
      "21-research-ideation/creative-thinking-for-research",
      "22-agent-native-research-artifact/rigor-reviewer") },
  @{ repo = "K-Dense-AI/scientific-agent-skills"; licence = "LICENSE.md"; paths = @(
      "skills/literature-review", "skills/scientific-critical-thinking",
      "skills/statistical-analysis", "skills/experimental-design",
      "skills/hypothesis-generation", "skills/peer-review", "skills/scientific-writing",
      "skills/citation-management", "skills/scikit-learn", "skills/transformers",
      "skills/pytorch-lightning", "skills/shap") }
)
foreach ($s in $sets) {
  $tmp = Join-Path ([System.IO.Path]::GetTempPath()) ([System.Guid]::NewGuid())
  git clone -q --depth 1 --filter=blob:none --sparse "https://github.com/$($s.repo)" $tmp
  git -C $tmp sparse-checkout set --no-cone "/$($s.licence)" @($s.paths) | Out-Null
  foreach ($path in $s.paths) {
    $name = (Split-Path $path -Leaf) -replace '^0-', '' -replace '-skill$', ''
    Remove-Item -Recurse -Force ".claude/skills/$name" -ErrorAction SilentlyContinue
    Copy-Item -Recurse (Join-Path $tmp $path) ".claude/skills/$name"
    Copy-Item (Join-Path $tmp $s.licence) ".claude/skills/$name/LICENSE"
    Set-Content ".claude/skills/$name/SOURCE" $s.repo
  }
  Remove-Item -Recurse -Force $tmp
}
git --no-pager status --short -- .claude/skills
