#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${1:-$ROOT_DIR/logs/v12_rerun_20260411_seed1234}"
IDX_FILE="$OUT_DIR/CHECKPOINT_INDEX.txt"

{
  echo "# Checkpoint index"
  echo "timestamp: $(date '+%F %T')"
  echo "output_dir: $OUT_DIR"
  echo ""

  files=$(ls -1 "$OUT_DIR"/transformer_*.pth 2>/dev/null | sort || true)
  if [[ -z "$files" ]]; then
    echo "(no checkpoint yet)"
  else
    echo "$files"
  fi
} > "$IDX_FILE"

echo "updated: $IDX_FILE"
