#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG_FILE="${1:-$ROOT_DIR/configs/ReID-Bank-V12-Dynamic-ReproLocked.yml}"
OUT_ROOT="${2:-$ROOT_DIR/logs/rebuttal_trainlevel}"
VISUAL_MODE="${3:-gray}"
GPU_2D="${4:-4}"
GPU_UNIGEO="${5:-6}"
SEED="${6:-1234}"
MAX_EPOCHS="${7:-180}"

PAIR_TAG="${VISUAL_MODE}_universal_seed${SEED}_$(date +%Y%m%d_%H%M%S)"
PAIR_DIR="$OUT_ROOT/$PAIR_TAG"
OUT_2D="$PAIR_DIR/2d_baseline"
OUT_UNIGEO="$PAIR_DIR/unigeo"

mkdir -p "$OUT_2D" "$OUT_UNIGEO"
cd "$ROOT_DIR"

for out_dir in "$OUT_2D" "$OUT_UNIGEO"; do
  cp "$CONFIG_FILE" "$out_dir/used_config_base.yml"
  cp "$0" "$out_dir/launch_script.sh"
done

cat > "$PAIR_DIR/README.md" <<EOF
# Rebuttal Paired Weak-Appearance Training

- visual_mode: $VISUAL_MODE
- seed: $SEED
- base_config: $CONFIG_FILE
- 2D baseline GPU: $GPU_2D
- UniGeo GPU: $GPU_UNIGEO
- train/test transform: INPUT.TRAIN_VISUAL_MODE=$VISUAL_MODE, TEST.VISUAL_MODE=$VISUAL_MODE
- datasets: same universal 9-dataset setting as the submitted/reproduced UniGeo config
- checkpoint/eval period: 30 epochs
- max_epochs: $MAX_EPOCHS
EOF

launch_one() {
  local run_name="$1"
  local gpu="$2"
  local use_dual="$3"
  local out_dir="$4"
  local port="$5"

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
  ' bash "$gpu" "$port" "$CONFIG_FILE" "$out_dir" "$use_dual" "$SEED" "$MAX_EPOCHS" "$VISUAL_MODE" \
    > "$out_dir/nohup.out" 2>&1
  local pid
  pid=$(pgrep -f "master_port=$port.*OUTPUT_DIR $out_dir" | head -n 1 || true)
  if [[ -z "$pid" ]]; then
    pid=$(pgrep -f "master_port=$port" | head -n 1 || true)
  fi
  echo "$pid" > "$out_dir/run.pid"
  echo "$run_name PID=$pid GPU=$gpu OUT=$out_dir"
}

launch_one "2D" "$GPU_2D" "False" "$OUT_2D" 12704
launch_one "UniGeo" "$GPU_UNIGEO" "True" "$OUT_UNIGEO" 12706

echo "$PAIR_DIR" > "$OUT_ROOT/latest_gray_pair.txt"
echo "PAIR_DIR=$PAIR_DIR"
