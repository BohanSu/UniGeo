#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG_FILE="${1:-$ROOT_DIR/configs/ReID-Bank-V12-Dynamic-FromOrigLog.yml}"
OUT_DIR="${2:-$ROOT_DIR/logs/v12_repro_legacy_seed1234}"
MASTER_PORT="${3:-12521}"
GPU_ID="${4:-3}"
VISIBLE_GPUS="${5:-0,1,2,3,4,5,6}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "$OUT_DIR"
cd "$ROOT_DIR"

export VERSREID_STRICT_DETERMINISM=0
export CUDA_VISIBLE_DEVICES="$VISIBLE_GPUS"

nohup "$PYTHON_BIN" -m torch.distributed.launch \
  --nproc_per_node=1 \
  --master_port="$MASTER_PORT" \
  --use_env \
  multi_scene_train.py \
  --config_file "$CONFIG_FILE" \
  MODEL.DIST_TRAIN True \
  MODEL.DEVICE_ID "['$GPU_ID']" \
  SOLVER.SEED 1234 \
  OUTPUT_DIR "$OUT_DIR" \
  > "$OUT_DIR/nohup.out" 2>&1 &

PID=$!
echo "$PID" > "$OUT_DIR/run.pid"
echo "STARTED PID=$PID"
echo "OUT_DIR=$OUT_DIR"
echo "LOG=$OUT_DIR/nohup.out"
