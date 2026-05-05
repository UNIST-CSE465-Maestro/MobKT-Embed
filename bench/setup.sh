#!/bin/bash
mkdir -p models datasets results
uv sync

# huggingface embedding models (2026-05-03)
REPO_LIST=(
  "codefuse-ai/F2LLM-v2-160M"
  "codefuse-ai/F2LLM-v2-330M"
  "codefuse-ai/F2LLM-v2-0.6B"
  "codefuse-ai/F2LLM-v2-1.7B"
  "codefuse-ai/F2LLM-v2-4B"
  "Qwen/Qwen3-Embedding-0.6B"
  "Qwen/Qwen3-Embedding-4B"
  "microsoft/harrier-oss-v1-270m"
  "microsoft/harrier-oss-v1-0.6b"
)

for repo in "${REPO_LIST[@]}"; do
  name="${repo##*/}"
  echo "[$(date +%T)] $repo"
  hf download "$repo" --local-dir "./models/$name"
done
echo "[$(date +%T)] done."

# git repo datasets (2026-05-03)
echo "[$(date +%T)] aSTS-EI"
git clone --depth 1 https://github.com/doheejin/aSTS-EI ./datasets/asts-ei
echo ""

# huggingface datasets (2026-05-03)
REPO_LIST=(
  "mteb/stsbenchmark-sts"
  "mteb/arxiv-clustering-s2s"
  "mteb/biorxiv-clustering-s2s"
  "mteb/medrxiv-clustering-s2s"
)

for repo in "${REPO_LIST[@]}"; do
  name="${repo##*/}"
  echo "[$(date +%T)] $repo"
  hf download --repo-type dataset "$repo" --local-dir "./datasets/$name"
  echo ""
done
echo "[$(date +%T)] done."
