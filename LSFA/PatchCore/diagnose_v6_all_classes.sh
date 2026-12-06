#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

ROOT="$(pwd)"

TRAIN="$ROOT/../Adaptation/experiments/v6_convergence"

EXP="$ROOT/experiments/v6_score_diagnostics"

mkdir -p "$EXP"

classes=(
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

# Check all required checkpoints.
for cls in "${classes[@]}"; do

    test -f "$TRAIN/$cls/SUCCESS"
    test -s "$TRAIN/$cls/final_checkpoint.pkl"

done

for idx in "${!classes[@]}"; do

    cls="${classes[$idx]}"

    WEIGHT="$TRAIN/$cls/final_checkpoint.pkl"

    OUT="$EXP/$cls/epoch19"

    mkdir -p "$OUT"

    hash="$(sha256sum "$WEIGHT" | awk '{print $1}')"

    # Reuse existing verified diagnostics.
    if [[ -f "$OUT/SUCCESS" &&
          -s "$OUT/image_scores.csv" &&
          -s "$OUT/fuser_coefficients.csv" &&
          -s "$OUT/metrics.txt" &&
          -f "$OUT/checkpoint.sha256" ]]; then

        if [[ "$(cat "$OUT/checkpoint.sha256")" == "$hash" ]]; then

            echo "SKIP: $cls"
            continue

        fi

    fi

    rm -f "$OUT/SUCCESS"

    echo ""
    echo "======================================"
    echo "Category: $cls"
    echo "Checkpoint: $WEIGHT"
    echo "======================================"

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
        --caption "v6_diagnostics_${cls}" \
        --weightpath "$WEIGHT" \
        --accfile "$OUT/acc.txt" \
        --score_diagnostics "$OUT" \
        2>&1 | tee "$OUT/evaluation.log"

    grep -E \
        "Class: ${cls},.*Image ROCAUC:" \
        "$OUT/evaluation.log" \
        | tail -n 1 > "$OUT/metrics.txt"

    test -s "$OUT/metrics.txt"
    test -s "$OUT/image_scores.csv"
    test -s "$OUT/fuser_coefficients.csv"

    printf '%s\n' "$hash" \
        > "$OUT/checkpoint.sha256"

    touch "$OUT/SUCCESS"

    echo "SUCCESS: $cls"

done

echo "===== ALL CLASS DIAGNOSTICS SUCCESS ====="
