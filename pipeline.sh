#!/bin/bash
# Reproduce the document profiling pipeline:
#   PDF -> markdown -> sentences -> KC profile -> view
# Produces outputs/<name>/{<name>.md, <name>_sents.jsonl, <name>_profile.jsonl, <name>_view.md}.
#
# Requires:
#   - per-component venvs: run ./setup.sh in mdify/, sentence/, profiler/
#     (and bench/setup.sh once to download the embedding models)
#   - STATICS_DIR pointing at the Statics2011 derived dir, only when the KC
#     index has not been built yet (see reproduce.sh for dataset acquisition)
#
# Usage: ./pipeline.sh <pdf> <name> [encoder]
set -euo pipefail
cd "$(dirname "$0")"

PDF="$(readlink -f "${1:?usage: ./pipeline.sh <pdf> <name> [encoder]}")"
NAME="${2:?usage: ./pipeline.sh <pdf> <name> [encoder]}"
ENCODER="${3:-Qwen3-Embedding-0.6B}"
TOPIC_SET="statics2011-f2011-knn"
INSTRUCTION="Given an engineering statics problem, retrieve the matching knowledge component label."
OUT="outputs/$NAME"
NPZ="profiler/centroids/${ENCODER}_${TOPIC_SET}.npz"
mkdir -p "$OUT"

# 1. PDF -> markdown
(cd mdify && uv run python mdify.py "$PDF" -o "../$OUT/$NAME.md")

# 2. markdown -> sentence jsonl
(cd sentence && uv run python sentence.py "../$OUT/$NAME.md" \
    -o "../$OUT/${NAME}_sents.jsonl" --source-id "$NAME")

# 3. KC index (built once, then cached) + sentence profiling
if [[ ! -f "$NPZ" ]]; then
  if [[ -z "${STATICS_DIR:-}" ]]; then
    echo "KC index $NPZ not built and STATICS_DIR is not set." >&2
    echo "See reproduce.sh for how to obtain Statics2011 (DataShop ds507)." >&2
    exit 1
  fi
  (cd profiler && uv run python profiler.py build --encoder "$ENCODER" \
      --topic-set "$TOPIC_SET" --method knn_1 --instruction "$INSTRUCTION")
fi
(cd profiler && uv run python profiler.py run --encoder "$ENCODER" \
    --topic-set "$TOPIC_SET" --input "../$OUT/${NAME}_sents.jsonl" \
    --output "../$OUT/${NAME}_profile.jsonl")

# 4. profile -> human-readable view
(cd profiler && uv run python ../render_view.py "../$OUT/${NAME}_profile.jsonl" \
    -o "../$OUT/${NAME}_view.md" --title "$NAME" --config "$ENCODER + knn_1" \
    --npz "centroids/${ENCODER}_${TOPIC_SET}.npz")

echo "done: $OUT/"
