#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${1:-$ROOT_DIR/logs/v12_rerun_$(date +%Y%m%d_%H%M%S)_seed1234}"
GPU_ID="${2:-3}"
MASTER_PORT="${3:-12431}"
VISIBLE_GPUS="${4:-0,1,2,3,4,5,6}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "$OUT_DIR"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="$VISIBLE_GPUS"

nohup "$PYTHON_BIN" -m torch.distributed.launch \
  --nproc_per_node=1 \
  --master_port="$MASTER_PORT" \
  --use_env \
  multi_scene_train.py \
  --config_file configs/ReID-Bank-V12-Dynamic.yml \
  MODEL.DIST_TRAIN True \
  MODEL.DEVICE_ID "['$GPU_ID']" \
  SOLVER.SEED 1234 \
  OUTPUT_DIR "$OUT_DIR" \
  > "$OUT_DIR/nohup.out" 2>&1 &

echo "$!" > "$OUT_DIR/run.pid"
echo "STARTED PID=$!"
echo "OUT_DIR=$OUT_DIR"
echo "LOG=$OUT_DIR/nohup.out"
