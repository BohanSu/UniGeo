#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SOURCE_DIR="${VERSREID_SOURCE_DIR:-$ROOT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-python}"
WORKTREE="${1:-${ROOT_DIR}_exact_mainlog_rerun}"
MASTER_PORT="${2:-12591}"
VISIBLE_GPUS="${3:-0,1,2,3,4,5,6}"
LOGICAL_GPU_ID="${4:-3}"

if [[ ! -d "$SOURCE_DIR" ]]; then
  echo "ERROR: missing source tree: $SOURCE_DIR" >&2
  exit 1
fi

mkdir -p "$WORKTREE"

rsync -a --delete \
  --exclude 'logs' \
  --exclude 'data' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  "$SOURCE_DIR/" "$WORKTREE/"

CONFIG_FILE="ReID-Bank-V12-Dynamic.yml"
if [[ ! -f "$WORKTREE/$CONFIG_FILE" && -f "$WORKTREE/configs/ReID-Bank-V12-Dynamic.yml" ]]; then
  CONFIG_FILE="configs/ReID-Bank-V12-Dynamic.yml"
fi

mkdir -p "$WORKTREE/logs/ReID-Bank" "$WORKTREE/logs/ReID-Bank-DualStream-V12-Dynamic"

cd "$WORKTREE"
export CUDA_VISIBLE_DEVICES="$VISIBLE_GPUS"

nohup "$PYTHON_BIN" -u -m torch.distributed.launch \
  --nproc_per_node=1 \
  --master_port="$MASTER_PORT" \
  multi_scene_train.py \
  --config_file "$CONFIG_FILE" \
  MODEL.DIST_TRAIN True \
  MODEL.DEVICE_ID "['$LOGICAL_GPU_ID']" \
  > logs/ReID-Bank-DualStream-V12-Dynamic/nohup.out 2>&1 &

PID=$!
echo "$PID" > logs/ReID-Bank-DualStream-V12-Dynamic/run.pid
echo "STARTED PID=$PID"
echo "SOURCE_DIR=$SOURCE_DIR"
echo "WORKTREE=$WORKTREE"
echo "CONFIG_FILE=$CONFIG_FILE"
echo "LOG=$WORKTREE/logs/ReID-Bank-DualStream-V12-Dynamic/nohup.out"
echo "CKPTS=$WORKTREE/logs/ReID-Bank/"
