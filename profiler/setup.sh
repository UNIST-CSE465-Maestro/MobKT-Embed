#!/bin/bash
mkdir -p datasets results ceontroids
uv sync
set -euo pipefail
cd "$(dirname "$0")"

# huggingface dataset (2026-05-05)
REPO_LIST=(
  "cais/mmlu"
)

for repo in "${REPO_LIST[@]}"; do
  name="${repo##*/}"
  target="./datasets/$name"
  if [[ -n "$(ls -A "$target" 2>/dev/null)" ]]; then
    echo "[$(date +%T)] $repo (skip)"
    continue
  fi
  echo "[$(date +%T)] $repo"
  hf download --repo-type dataset "$repo" --local-dir "$target"
  echo ""
done
echo "[$(date +%T)] done."
