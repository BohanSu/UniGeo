#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_FILE="${1:-$ROOT_DIR/configs/ReID-Bank-V12-Dynamic-FromOrigLog.yml}"
RUN_TAG="${2:-v12_repro_closebaseline_envonly_gpu6_seed1234_$(date +%Y%m%d_%H%M%S)}"
MASTER_PORT="${3:-12561}"
GPU_ID="${4:-6}"

OUT_DIR="$ROOT_DIR/logs/$RUN_TAG"
DATA_ROOT="${VERSREID_DATA_ROOT:-$ROOT_DIR/data}"
LINK_PATH="$ROOT_DIR/data"

mkdir -p "$OUT_DIR"
cd "$ROOT_DIR"

if [[ ! -x "$(command -v "$PYTHON_BIN")" && ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: missing python interpreter: $PYTHON_BIN"
  exit 1
fi

if [[ ! -d "$DATA_ROOT" ]]; then
  echo "ERROR: missing data root: $DATA_ROOT"
  exit 1
fi

if [[ -L "$LINK_PATH" ]]; then
  current_target="$(readlink -f "$LINK_PATH")"
  if [[ "$current_target" != "$(readlink -f "$DATA_ROOT")" ]]; then
    rm -f "$LINK_PATH"
    ln -s "$DATA_ROOT" "$LINK_PATH"
  fi
elif [[ ! -e "$LINK_PATH" ]]; then
  ln -s "$DATA_ROOT" "$LINK_PATH"
fi

cp "$CONFIG_FILE" "$OUT_DIR/used_config.yml"
cp "$0" "$OUT_DIR/launch_script.sh"

export VERSREID_STRICT_DETERMINISM=0
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6

nohup "$PYTHON_BIN" -u -m torch.distributed.launch \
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
echo "PYTHON_BIN=$PYTHON_BIN"
echo "OUT_DIR=$OUT_DIR"
echo "LOG=$OUT_DIR/nohup.out"
