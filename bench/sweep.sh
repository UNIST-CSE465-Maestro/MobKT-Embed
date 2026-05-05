#!/bin/bash
set +e
cd "$(dirname "$0")"
mkdir -p results

for m in models/*/; do
  mname=$(basename "${m%/}")
  case "$mname" in
    *-4B) batch_size=2 ;;
    *-1.7B) batch_size=8 ;;
    *) batch_size=16 ;;
  esac
  for d in datasets/*/; do
    dname=$(basename "${d%/}")
    out="results/${mname}_${dname}.json"
    if [[ -f "$out" ]]; then
      echo "[$(date +%T)] Skipping $mname --> $dname"
      continue
    fi
    echo "[$(date +%T)] $mname --> $dname (batch_size=$batch_size)"
    uv run python bench.py --model "$mname" --dataset "$dname" --batch-size "$batch_size" --cap-per-job 1000
    echo ""
  done
done
echo "[$(date +%T)] done."
