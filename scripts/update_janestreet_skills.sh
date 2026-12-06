#!/usr/bin/env bash
# Re-vendor Jane Street agent skills (MIT, https://github.com/janestreet/agent_skills)
# into .claude/skills/, pinned in git. Currently vendors `socratic-tutor` for structured
# Socratic drilling on the lessons and experiments.
# Review the diff before committing: skills are instructions your agent follows.
# PowerShell version: scripts/update_janestreet_skills.ps1.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="janestreet/agent_skills"
SKILLS="socratic-tutor"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
git clone -q --depth 1 --filter=blob:none --sparse "https://github.com/$REPO" "$tmp/r"
# shellcheck disable=SC2086
git -C "$tmp/r" sparse-checkout set --no-cone "/LICENSE.md" $SKILLS >/dev/null
for path in $SKILLS; do
  name=$(basename "$path")
  rm -rf ".claude/skills/$name"
  cp -R "$tmp/r/$path" ".claude/skills/$name"
  cp "$tmp/r/LICENSE.md" ".claude/skills/$name/LICENSE"
  echo "$REPO" > ".claude/skills/$name/SOURCE"
done
git --no-pager status --short -- .claude/skills
