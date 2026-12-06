#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$(realpath "$0")")"

ROOT="$PWD"
TRAIN="$ROOT/../Adaptation/experiments/v6_convergence"
EXP="$ROOT/experiments/v6_convergence_evaluation"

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

mkdir -p "$EXP"

for idx in "${!CLASSES[@]}"; do

    cls="${CLASSES[$idx]}"

    OUT="$EXP/$cls"
    WEIGHT="$TRAIN/$cls/final_checkpoint.pkl"

    mkdir -p "$OUT"

    if [[ -f "$OUT/SUCCESS" && \
          -s "$OUT/metrics.txt" ]]; then

        echo "Already evaluated: $cls"
        continue
    fi

    test -f "$TRAIN/$cls/SUCCESS"
    test -s "$WEIGHT"

    echo "========================================"
    echo "Evaluating: $cls"
    echo "Progress: $((idx+1))/10"
    echo "========================================"

    CUDA_VISIBLE_DEVICES=0 \
    PYTHONFAULTHANDLER=1 \
    /usr/bin/time -v \
    python -u -X faulthandler main.py \
        --method_name DINO+Point_MAE \
        --memory_bank multiple \
        --rgb_backbone_name vit_base_patch8_224_dino \
        --xyz_backbone_name Point_MAE \
        --group_size 128 \
        --num_group 1024 \
        --classname "$idx" \
        --epoch 19 \
        --max_sample 400 \
        --caption "v6_convergence_${cls}" \
        --weightpath "$WEIGHT" \
        --accfile "$OUT/acc.txt" \
        2>&1 | tee "$OUT/evaluation.log"

    grep "Class: ${cls},.*Image ROCAUC:" \
        "$OUT/evaluation.log" \
        | tail -n 1 > "$OUT/metrics.txt"

    test -s "$OUT/metrics.txt"

    cp results/image_rocauc_results.md "$OUT/"
    cp results/pixel_rocauc_results.md "$OUT/"
    cp results/aupro_results.md "$OUT/"

    touch "$OUT/SUCCESS"

    cat "$OUT/metrics.txt"

done

echo "========================================"
echo "ALL 10 CLASSES EVALUATION: SUCCESS"
echo "========================================"

