#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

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

ROOT="experiments/baseline_v2_evaluation"
WEIGHT="../Adaptation/savemodelnew/epoch1_baseline_v2_retry.pkl"

test -s "$WEIGHT"

mkdir -p "$ROOT" logs results pred_maps

for i in "${!classes[@]}"
do
    cls="${classes[$i]}"
    output="$ROOT/$cls"

    mkdir -p "$output"

    if [ -f "$output/SUCCESS" ]; then
        echo "Skip completed class: $cls"
        continue
    fi

    echo "======================================"
    echo "Baseline V2 Evaluation: $cls"
    echo "======================================"

    MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=0 \
    /usr/bin/time -v python -u main.py \
        --method_name DINO+Point_MAE \
        --memory_bank multiple \
        --rgb_backbone_name vit_base_patch8_224_dino \
        --xyz_backbone_name Point_MAE \
        --group_size 128 \
        --num_group 1024 \
        --classname "$i" \
        --epoch 1 \
        --max_sample 400 \
        --caption baseline_v2 \
        --weightpath "$WEIGHT" \
        --accfile "$output/acc.txt" \
        2>&1 | tee "$output/evaluation.log"

    grep -E "Class: ${cls},.*Image ROCAUC" \
        "$output/evaluation.log" \
        > "$output/metrics.txt"

    cp results/image_rocauc_results.md "$output/"
    cp results/pixel_rocauc_results.md "$output/"
    cp results/aupro_results.md "$output/"

    touch "$output/SUCCESS"

    echo "Completed: $cls"
done

echo "Baseline V2 Evaluation: SUCCESS"
