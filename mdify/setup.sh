#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
uv sync
echo "[$(date +%T)] done."
