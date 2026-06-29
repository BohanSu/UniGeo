#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG_FILE="${1:-$ROOT_DIR/configs/ReID-Bank-V12-Dynamic-ReproLocked.yml}"
OUT_DIR="${2:-$ROOT_DIR/logs/rebuttal_trainlevel/single_train_$(date +%Y%m%d_%H%M%S)}"
GPU_ID="${3:-6}"
USE_DUAL="${4:-False}"
VISUAL_MODE="${5:-normal}"
SEED="${6:-1234}"
MAX_EPOCHS="${7:-180}"
MASTER_PORT="${8:-12716}"

mkdir -p "$OUT_DIR"
cd "$ROOT_DIR"

cp "$CONFIG_FILE" "$OUT_DIR/used_config_base.yml"
cp "$0" "$OUT_DIR/launch_script.sh"
cat > "$OUT_DIR/README.md" <<EOF
# Rebuttal Single Training

- use_dual_stream: $USE_DUAL
- visual_mode: $VISUAL_MODE
- seed: $SEED
- max_epochs: $MAX_EPOCHS
- gpu: $GPU_ID
- base_config: $CONFIG_FILE
EOF

setsid -f bash -c '
  set -euo pipefail
  export CUDA_VISIBLE_DEVICES="$1"
  export VERSREID_STRICT_DETERMINISM=0
  export OMP_NUM_THREADS=1
  exec torchrun --nproc_per_node=1 --master_port="$2" \
    multi_scene_train.py \
    --config_file "$3" \
    OUTPUT_DIR "$4" \
    MODEL.DIST_TRAIN True \
    MODEL.DEVICE_ID "[\"0\"]" \
    MODEL.USE_DUAL_STREAM "$5" \
    MODEL.DUAL_STREAM_FUSION kpr_fusion \
    SOLVER.SEED "$6" \
    SOLVER.MAX_EPOCHS "$7" \
    SOLVER.CHECKPOINT_PERIOD 30 \
    SOLVER.EVAL_PERIOD 30 \
    INPUT.TRAIN_VISUAL_MODE "$8" \
    TEST.VISUAL_MODE "$8"
' bash "$GPU_ID" "$MASTER_PORT" "$CONFIG_FILE" "$OUT_DIR" "$USE_DUAL" "$SEED" "$MAX_EPOCHS" "$VISUAL_MODE" \
  > "$OUT_DIR/nohup.out" 2>&1

PID=$(pgrep -f "master_port=$MASTER_PORT.*OUTPUT_DIR $OUT_DIR" | head -n 1 || true)
if [[ -z "$PID" ]]; then
  PID=$(pgrep -f "master_port=$MASTER_PORT" | head -n 1 || true)
fi
echo "$PID" > "$OUT_DIR/run.pid"
echo "STARTED PID=$PID"
echo "OUT_DIR=$OUT_DIR"
echo "LOG=$OUT_DIR/nohup.out"
