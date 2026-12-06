#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

ROOT="experiments/baseline_v4_all_epochs"

CLASSES=(
    bagel cable_gland carrot cookie dowel
    foam peach potato rope tire
)

mkdir -p "$ROOT" logs results

export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg
export PYTHONFAULTHANDLER=1

# Verify all checkpoints before evaluation
for epoch in 0 1 2 3
do
    WEIGHT="../Adaptation/savemodelnew/epoch${epoch}_baseline_v4.pkl"

    if [[ ! -s "$WEIGHT" ]]; then
        echo "Missing checkpoint: $WEIGHT"
        exit 1
    fi
done

for epoch in 0 1 2 3
do
    WEIGHT="../Adaptation/savemodelnew/epoch${epoch}_baseline_v4.pkl"

    EPOCH_ROOT="$ROOT/epoch${epoch}"

    mkdir -p "$EPOCH_ROOT"

    echo "===================================="
    echo "Evaluating Epoch $epoch"
    echo "Checkpoint: $WEIGHT"
    echo "===================================="

    for idx in "${!CLASSES[@]}"
    do
        cls="${CLASSES[$idx]}"
        OUT="$EPOCH_ROOT/$cls"

        mkdir -p "$OUT"

        if [[ -f "$OUT/SUCCESS" && -s "$OUT/metrics.txt" ]]; then
            echo "Skip completed: epoch${epoch}/$cls"
            continue
        fi

        echo "Evaluating: epoch${epoch}/$cls"

        sha256sum "$WEIGHT" > "$OUT/checkpoint_sha256.txt"

        /usr/bin/time -v \
        python -u -X faulthandler main.py \
            --method_name DINO+Point_MAE \
            --memory_bank multiple \
            --rgb_backbone_name vit_base_patch8_224_dino \
            --xyz_backbone_name Point_MAE \
            --group_size 128 \
            --num_group 1024 \
            --classname "$idx" \
            --epoch "$epoch" \
            --max_sample 400 \
            --caption "baseline_v4_epoch${epoch}" \
            --weightpath "$WEIGHT" \
            --accfile "$OUT/acc.txt" \
            2>&1 | tee "$OUT/evaluation.log"

        grep -E "Class: ${cls},.*Image ROCAUC:" \
            "$OUT/evaluation.log" \
            > "$OUT/metrics.txt"

        cp results/image_rocauc_results.md "$OUT/"
        cp results/pixel_rocauc_results.md "$OUT/"
        cp results/aupro_results.md "$OUT/"

        touch "$OUT/SUCCESS"

        echo "SUCCESS: epoch${epoch}/$cls"
    done
done

echo "All checkpoint evaluations: SUCCESS"
