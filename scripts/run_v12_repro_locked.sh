#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG_FILE="${1:-$ROOT_DIR/configs/ReID-Bank-V12-Dynamic-ReproLocked.yml}"
OUT_DIR="${2:-$ROOT_DIR/logs/v12_repro_locked_seed1234}"
GPU_ID="${3:-0}"
MASTER_PORT="${4:-12501}"

mkdir -p "$OUT_DIR"
cd "$ROOT_DIR"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONHASHSEED=1234
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1

nohup torchrun --nproc_per_node=1 --master_port="$MASTER_PORT" \
  multi_scene_train.py \
  --config_file "$CONFIG_FILE" \
  OUTPUT_DIR "$OUT_DIR" \
  MODEL.DIST_TRAIN True \
  MODEL.DEVICE_ID "['0']" \
  SOLVER.SEED 1234 \
  > "$OUT_DIR/nohup.out" 2>&1 &

PID=$!
echo "$PID" > "$OUT_DIR/run.pid"
echo "STARTED PID=$PID"
echo "OUT_DIR=$OUT_DIR"
echo "LOG=$OUT_DIR/nohup.out"
