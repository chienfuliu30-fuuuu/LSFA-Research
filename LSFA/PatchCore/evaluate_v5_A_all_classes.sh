#!/usr/bin/env bash

set -euo pipefail

cd "$HOME/workspace/LSFA/PatchCore"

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

TRAIN_ROOT="$HOME/workspace/LSFA/Adaptation/experiments/baseline_v5_A"

ROOT="$PWD/experiments/baseline_v5_A_evaluation"

mkdir -p "$ROOT"

export CUDA_VISIBLE_DEVICES=0
export PYTHONFAULTHANDLER=1

for idx in "${!CLASSES[@]}"; do

    cls="${CLASSES[$idx]}"

    OUT="$ROOT/$cls"

    WEIGHT="$TRAIN_ROOT/$cls/final_checkpoint.pkl"

    mkdir -p "$OUT"

    echo ""
    echo "========================================"
    echo "Evaluating category: $cls"
    echo "Progress: $((idx+1))/10"
    echo "========================================"

    if [[ ! -f "$TRAIN_ROOT/$cls/TRAIN_SUCCESS" \
       || ! -s "$WEIGHT" ]]; then

        echo "ERROR: Missing trained checkpoint: $cls"
        exit 1

    fi

    if [[ -f "$OUT/SUCCESS" \
       && -s "$OUT/metrics.txt" \
       && -f "$OUT/checkpoint_sha256.txt" ]]; then

        if sha256sum -c "$OUT/checkpoint_sha256.txt"; then
            echo "Already evaluated: $cls"
            continue
        fi

    fi

    rm -f "$OUT/SUCCESS"

    sha256sum "$WEIGHT" \
        > "$OUT/checkpoint_sha256.txt"

    /usr/bin/time -v \
    python -u -X faulthandler main.py \
        --method_name DINO+Point_MAE \
        --memory_bank multiple \
        --rgb_backbone_name vit_base_patch8_224_dino \
        --xyz_backbone_name Point_MAE \
        --group_size 128 \
        --num_group 1024 \
        --classname "$idx" \
        --epoch 1 \
        --max_sample 400 \
        --caption "baseline_v5_A_${cls}" \
        --weightpath "$WEIGHT" \
        --accfile "$OUT/acc.txt" \
        2>&1 | tee "$OUT/evaluation.log"

    grep -E \
        "Class: ${cls},.*Image ROCAUC:" \
        "$OUT/evaluation.log" \
        | tail -n 1 \
        > "$OUT/metrics.txt"

    test -s "$OUT/metrics.txt"

    cp results/image_rocauc_results.md "$OUT/"
    cp results/pixel_rocauc_results.md "$OUT/"
    cp results/aupro_results.md "$OUT/"

    touch "$OUT/SUCCESS"

    echo "Evaluation completed: $cls"

    cat "$OUT/metrics.txt"

done

echo ""
echo "========================================"
echo "ALL 10 CLASSES EVALUATION: SUCCESS"
echo "========================================"

