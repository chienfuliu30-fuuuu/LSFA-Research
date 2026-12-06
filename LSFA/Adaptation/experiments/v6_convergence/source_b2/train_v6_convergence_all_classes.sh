#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$(realpath "$0")")"

ROOT="$PWD"
EXP="$ROOT/experiments/v6_convergence"
LOG="$ROOT/logs/v6_convergence"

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

mkdir -p "$EXP" "$LOG" "$ROOT/savemodelnew"

for idx in "${!CLASSES[@]}"; do

    cls="${CLASSES[$idx]}"

    OUT="$EXP/$cls"
    LOGDIR="$LOG/$cls"

    mkdir -p "$OUT" "$LOGDIR"

    echo ""
    echo "========================================"
    echo "V6-CONVERGENCE TRAINING"
    echo "Category: $cls"
    echo "Class ID: $idx"
    echo "Progress: $((idx+1))/10"
    echo "Start time: $(date)"
    echo "========================================"

    if [[ -f "$OUT/SUCCESS" && \
          -s "$OUT/final_checkpoint.pkl" ]]; then

        echo "Already completed: $cls"
        continue
    fi

    # Avoid mixing TensorBoard logs from failed attempts.
    RUN_ID="$(date +%Y%m%d_%H%M%S)"
    RUN_LOG="$LOGDIR/$RUN_ID"
    mkdir -p "$RUN_LOG"

    SAVE="_v6_convergence_${cls}_${RUN_ID}.pkl"

    printf '%s\n' "$RUN_LOG" \
        > "$OUT/tensorboard_path.txt"

    LSFA_QUEUE_DIR="$OUT/queues/$RUN_ID" \
    CUDA_VISIBLE_DEVICES=0 \
    PYTHONFAULTHANDLER=1 \
    /usr/bin/time -v \
    python -u -X faulthandler fusion_pretrain_v6.py \
        --single_class \
        --classname "$idx" \
        --batch_size 16 \
        --accum_iter 2 \
        --epochs 20 \
        --lr 0.0003 \
        --min_lr 0.000001 \
        --warmup_epochs 1 \
        --weight_decay 0.01 \
        --ifc_warmup_iters 0 \
        --lr_schedule_mode update \
        --num_workers 0 \
        --seed 0 \
        --output_dir "$OUT" \
        --log_dir "$RUN_LOG" \
        --savename "$SAVE" \
        2>&1 | tee "$RUN_LOG/training.log"

    FINAL="$ROOT/savemodelnew/epoch19${SAVE}"

    if [[ ! -s "$FINAL" ]]; then
        echo "ERROR: Final checkpoint missing"
        exit 1
    fi

    # Check checkpoint tensors before marking success.
    python - "$FINAL" <<'PY'
import sys
import torch

state = torch.load(sys.argv[1], map_location="cpu")

assert isinstance(state, dict)
assert len(state) > 0

for name, tensor in state.items():
    if torch.is_tensor(tensor):
        assert torch.isfinite(tensor).all(), name

print("Checkpoint validation: SUCCESS")
PY

    cp "$FINAL" "$OUT/final_checkpoint.pkl"

    sha256sum "$OUT/final_checkpoint.pkl" \
        > "$OUT/checkpoint.sha256"

    touch "$OUT/SUCCESS"

    echo "Training completed: $cls"
    echo "Finish time: $(date)"

done

echo ""
echo "========================================"
echo "V6-CONVERGENCE ALL 10 CLASSES: SUCCESS"
echo "========================================"

