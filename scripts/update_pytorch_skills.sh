#!/usr/bin/env bash
# Re-vendor PyTorch's agent skills (https://github.com/meta-pytorch/skills) into
# .claude/skills/, pinned in git:
#   profile-model             find where a model's training or inference time goes
#   analyze-memory-snapshot   read a CUDA memory snapshot (sizing the language-model stages)
#   debug-graph-breaks        diagnose torch.compile graph breaks
# Review the diff before committing: skills are instructions your agent follows.
# PowerShell version: scripts/update_pytorch_skills.ps1.
set -euo pipefail
cd "$(dirname "$0")/.."
skills=(profile-model analyze-memory-snapshot debug-graph-breaks)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL https://codeload.github.com/meta-pytorch/skills/tar.gz/refs/heads/main \
  | tar -xz -C "$tmp" --strip-components=1
for skill in "${skills[@]}"; do
  rm -rf ".claude/skills/$skill"
  cp -R "$tmp/skills/$skill" ".claude/skills/$skill"
  cp "$tmp/LICENSE" ".claude/skills/$skill/LICENSE"
done
git status --short -- "${skills[@]/#/.claude/skills/}"
