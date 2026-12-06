#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

ROOT="experiments/no_adapter"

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

mkdir -p "$ROOT" logs results pred_maps

export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg
export PYTHONFAULTHANDLER=1

for idx in "${!CLASSES[@]}"; do

    cls="${CLASSES[$idx]}"
    OUT="$ROOT/$cls"

    mkdir -p "$OUT"

    if [[ -f "$OUT/SUCCESS" && -s "$OUT/metrics.txt" ]]; then
        echo "Skip completed: $cls"
        continue
    fi

    echo "=================================="
    echo "No Adapter Evaluation: $cls"
    echo "=================================="

    /usr/bin/time -v python -u -X faulthandler main.py \
        --method_name DINO+Point_MAE \
        --memory_bank multiple \
        --rgb_backbone_name vit_base_patch8_224_dino \
        --xyz_backbone_name Point_MAE \
        --group_size 128 \
        --num_group 1024 \
        --classname "$idx" \
        --epoch 0 \
        --max_sample 400 \
        --caption no_adapter \
        --disable_adapter \
        --accfile "$OUT/acc.txt" \
        2>&1 | tee "$OUT/evaluation.log"

    grep -E "Class: ${cls},.*Image ROCAUC:" \
        "$OUT/evaluation.log" > "$OUT/metrics.txt"

    cp results/image_rocauc_results.md "$OUT/"
    cp results/pixel_rocauc_results.md "$OUT/"
    cp results/aupro_results.md "$OUT/"

    touch "$OUT/SUCCESS"

done

echo "No Adapter Evaluation: SUCCESS"
