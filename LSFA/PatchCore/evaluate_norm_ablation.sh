#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

ROOT="experiments/norm_ablation"

WEIGHT="../Adaptation/savemodelnew/epoch0_baseline_v4.pkl"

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

export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg
export PYTHONFAULTHANDLER=1

mkdir -p "$ROOT" logs results pred_maps

test -s "$WEIGHT"

sha256sum "$WEIGHT" > "$ROOT/checkpoint_sha256.txt"

for exp in A3 A2; do

    for idx in "${!CLASSES[@]}"; do

        cls="${CLASSES[$idx]}"
        OUT="$ROOT/$exp/$cls"

        mkdir -p "$OUT"

        if [[ -f "$OUT/SUCCESS" && -s "$OUT/metrics.txt" ]]; then
            echo "Skip completed: $exp / $cls"
            continue
        fi

        EXTRA_ARGS=(--independent_norm)

        if [[ "$exp" == "A2" ]]; then

            EXTRA_ARGS+=(--disable_adapter)

        else

            EXTRA_ARGS+=(--weightpath "$WEIGHT")

        fi

        echo "======================================"
        echo "Experiment: $exp"
        echo "Category: $cls"
        echo "======================================"

        /usr/bin/time -v \
        python -u -X faulthandler main.py \
            --method_name DINO+Point_MAE \
            --memory_bank multiple \
            --rgb_backbone_name vit_base_patch8_224_dino \
            --xyz_backbone_name Point_MAE \
            --group_size 128 \
            --num_group 1024 \
            --classname "$idx" \
            --epoch 0 \
            --max_sample 400 \
            --caption "${exp}_independent_norm" \
            --accfile "$OUT/acc.txt" \
            "${EXTRA_ARGS[@]}" \
            2>&1 | tee "$OUT/evaluation.log"

        grep -E "Class: ${cls},.*Image ROCAUC:" \
            "$OUT/evaluation.log" > "$OUT/metrics.txt"

        grep -F "[Normalization] Independent RGB / XYZ" \
            "$OUT/evaluation.log"

        grep -F "[Normalization Statistics]" \
            "$OUT/evaluation.log" \
            > "$OUT/normalization_stats.txt"

        cp results/image_rocauc_results.md "$OUT/"
        cp results/pixel_rocauc_results.md "$OUT/"
        cp results/aupro_results.md "$OUT/"

        touch "$OUT/SUCCESS"

        echo "$exp / $cls: SUCCESS"

    done

done

echo "All Normalization Experiments: SUCCESS"
