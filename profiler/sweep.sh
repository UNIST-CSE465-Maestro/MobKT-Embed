#!/bin/bash
set +e
cd "$(dirname "$0")"
mkdir -p centroids results

for m in models/*/; do
  mname=$(basename "${m%/}")
  case "$mname" in
    *-4B) batch_size=2 ;;
    *-1.7B) batch_size=8 ;;
    *) batch_size=16 ;;
  esac
  out="results/${mname}_mmlu-all_mmlu-test.json"
  if [[ -f "$out" ]]; then
    echo "[$(date +%T)] Skipping $mname"
    continue
  fi
  echo "[$(date +%T)] $mname (batch_size=$batch_size)"
  uv run python bench-profiler.py --encoder "$mname" --batch-size "$batch_size"
  echo ""
done
echo "[$(date +%T)] done."
