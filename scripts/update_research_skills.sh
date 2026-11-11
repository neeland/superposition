#!/usr/bin/env bash
# Re-vendor research agent skills into .claude/skills/, pinned in git:
#   Orchestra AI Research Skills (MIT, https://github.com/Orchestra-Research/AI-research-SKILLs)
#     interpretability libraries, research ideation, paper writing, autoresearch, rigour review
#   K-Dense Scientific Agent Skills (https://github.com/K-Dense-AI/scientific-agent-skills)
#     literature review, critical thinking, statistics, experimental design, writing, libraries
# Only the skills this repo uses are vendored (both collections are large): add a path to the
# lists below to vendor another. A sparse checkout fetches just those folders.
# Review the diff before committing: skills are instructions your agent follows.
# PowerShell version: scripts/update_research_skills.ps1.
set -euo pipefail
cd "$(dirname "$0")/.."
ORCHESTRA="0-autoresearch-skill 04-mechanistic-interpretability/transformer-lens
  04-mechanistic-interpretability/saelens 04-mechanistic-interpretability/nnsight
  04-mechanistic-interpretability/pyvene 20-ml-paper-writing/ml-paper-writing
  21-research-ideation/brainstorming-research-ideas
  21-research-ideation/creative-thinking-for-research
  22-agent-native-research-artifact/rigor-reviewer"
KDENSE="skills/literature-review skills/scientific-critical-thinking skills/statistical-analysis
  skills/experimental-design skills/hypothesis-generation skills/peer-review
  skills/scientific-writing skills/citation-management skills/scikit-learn skills/transformers
  skills/pytorch-lightning skills/shap"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
vendor() {  # vendor <repo> <licence file> <paths...>
  local repo=$1 licence=$2; shift 2
  git clone -q --depth 1 --filter=blob:none --sparse "https://github.com/$repo" "$tmp/r"
  git -C "$tmp/r" sparse-checkout set --no-cone "/$licence" "$@" >/dev/null
  for path in "$@"; do
    name=$(basename "$path"); name=${name#0-}; name=${name%-skill}   # 0-autoresearch-skill -> autoresearch
    rm -rf ".claude/skills/$name"
    cp -R "$tmp/r/$path" ".claude/skills/$name"
    cp "$tmp/r/$licence" ".claude/skills/$name/LICENSE"
    echo "$repo" > ".claude/skills/$name/SOURCE"
  done
  rm -rf "$tmp/r"
}
# shellcheck disable=SC2086
vendor Orchestra-Research/AI-research-SKILLs LICENSE $ORCHESTRA
# shellcheck disable=SC2086
vendor K-Dense-AI/scientific-agent-skills LICENSE.md $KDENSE
git --no-pager status --short -- .claude/skills | head -40
