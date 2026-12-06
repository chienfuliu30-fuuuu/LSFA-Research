#!/usr/bin/env bash

set -euo pipefail

cd "$HOME/workspace/LSFA/Adaptation"

CLASSES=(
    bagel
    cable_gland
    carrot
    cookie
    dowel
    foam
    peach
    potato
    rope
    tire
)

ROOT="$PWD/experiments/baseline_v5_A"
LOG_ROOT="$PWD/logs/baseline_v5_A"

mkdir -p "$ROOT" "$LOG_ROOT" savemodelnew

for idx in "${!CLASSES[@]}"; do

    cls="${CLASSES[$idx]}"

    OUT="$ROOT/$cls"
    LOG_DIR="$LOG_ROOT/$cls"

    SAVE_NAME="_baseline_v5_A_${cls}.pkl"

    FINAL_WEIGHT="$PWD/savemodelnew/epoch1${SAVE_NAME}"

    mkdir -p "$OUT" "$LOG_DIR"

    echo ""
    echo "========================================"
    echo "Training category: $cls"
    echo "Class ID: $idx"
    echo "Progress: $((idx+1))/10"
    echo "========================================"

    if [[ -f "$OUT/TRAIN_SUCCESS" \
       && -s "$OUT/final_checkpoint.pkl" ]]; then

        echo "Already completed: $cls"
        continue

    fi

    RUN_ID="$(date +%Y%m%d_%H%M%S)"

    ATTEMPT="$OUT/attempt_$RUN_ID"
    ATTEMPT_LOG="$LOG_DIR/attempt_$RUN_ID"

    mkdir -p "$ATTEMPT" "$ATTEMPT_LOG"

    SAVE_NAME="_baseline_v5_A_${cls}_${RUN_ID}.pkl"

    FINAL_WEIGHT="$PWD/savemodelnew/epoch1${SAVE_NAME}"

    export LSFA_QUEUE_DIR="$ATTEMPT/queues"
    export CUDA_VISIBLE_DEVICES=0
    export PYTHONFAULTHANDLER=1

    /usr/bin/time -v \
    python -u -X faulthandler fusion_pretrain_v5.py \
        --single_class \
        --classname "$idx" \
        --batch_size 8 \
        --accum_iter 16 \
        --epochs 2 \
        --lr 0.0003 \
        --min_lr 0.0 \
        --warmup_epochs 1 \
        --weight_decay 0.01 \
        --ifc_warmup_iters 60 \
        --lr_schedule_mode original \
        --num_workers 0 \
        --seed 0 \
        --output_dir "$ATTEMPT" \
        --log_dir "$ATTEMPT_LOG" \
        --savename "$SAVE_NAME" \
        2>&1 | tee "$ATTEMPT/training.log"

    if [[ ! -s "$FINAL_WEIGHT" ]]; then
        echo "ERROR: Final checkpoint not found"
        exit 1
    fi

    python - "$FINAL_WEIGHT" <<'PY'
import sys
import torch

path = sys.argv[1]

state = torch.load(
    path,
    map_location="cpu"
)

tensors = [
    v for v in state.values()
    if torch.is_tensor(v)
]

assert len(tensors) == 32, (
    f"Unexpected tensor count: {len(tensors)}"
)

assert all(
    torch.isfinite(v).all().item()
    for v in tensors
), "Non-finite checkpoint detected"

print("Checkpoint:", path)
print("Tensor count:", len(tensors))
print("Checkpoint verification: SUCCESS")
PY

    cp "$FINAL_WEIGHT" "$OUT/final_checkpoint.pkl"

    sha256sum "$OUT/final_checkpoint.pkl" \
        > "$OUT/checkpoint_sha256.txt"

    printf '%s\n' "$ATTEMPT" \
        > "$OUT/latest_attempt.txt"

    printf '%s\n' "$ATTEMPT_LOG" \
        > "$OUT/tensorboard_path.txt"

    touch "$OUT/TRAIN_SUCCESS"

    echo "Training completed: $cls"

done

echo ""
echo "========================================"
echo "ALL 10 CLASSES TRAINING: SUCCESS"
echo "========================================"

