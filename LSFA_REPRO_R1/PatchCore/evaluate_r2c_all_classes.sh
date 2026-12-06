#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

export LSFA_DATASET_ROOT="$HOME/workspace/datasets/mvtec3d_preprocessed"
export LSFA_R1_SKIP_TEST_CACHE=1
export MPLBACKEND=Agg
export CUDA_VISIBLE_DEVICES=0

RUN_ID=20261204_224554

WEIGHT="$HOME/workspace/LSFA_REPRO_R1/Adaptation/experiments/r2c_rotation/$RUN_ID/final_checkpoint.pkl"

ROOT="$PWD/experiments/r2c_rotation_evaluation/$RUN_ID"

EXPECTED_HASH="58b56df63dc1bdf22885b0fae45f316bb33fb42f3ebae55d721424c296a903dc"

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

mkdir -p "$ROOT" results pred_maps

test -f "$WEIGHT"

echo "$EXPECTED_HASH  $WEIGHT" | sha256sum -c -

for idx in "${!CLASSES[@]}"
do
    cls="${CLASSES[$idx]}"
    OUT="$ROOT/$cls"

    mkdir -p "$OUT"

    echo ""
    echo "===================================="
    echo "Category: $cls"
    echo "Progress: $((idx + 1))/10"
    echo "===================================="

    # Skip verified completed experiments.
    if [[ -f "$OUT/SUCCESS" &&
          -s "$OUT/metrics.txt" &&
          -s "$OUT/checkpoint.sha256" ]] &&
       grep -Fq "$EXPECTED_HASH" "$OUT/checkpoint.sha256"
    then
        echo "[SKIP] $cls already completed"
        cat "$OUT/metrics.txt"
        continue
    fi

    rm -f "$OUT/SUCCESS"

    sha256sum "$WEIGHT" > "$OUT/checkpoint.sha256"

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
        --caption r2c_rotation \
        --weightpath "$WEIGHT" \
        --accfile "$OUT/acc.txt" \
        2>&1 | tee "$OUT/evaluation.log"

    grep -E \
        "Class: ${cls},.*Image ROCAUC:" \
        "$OUT/evaluation.log" \
        > "$OUT/metrics.txt"

    cp results/image_rocauc_results.md "$OUT/"
    cp results/pixel_rocauc_results.md "$OUT/"
    cp results/aupro_results.md "$OUT/"

    touch "$OUT/SUCCESS"

    cat "$OUT/metrics.txt"

    echo "[SUCCESS] $cls"

done

echo ""
echo "ALL R2-C CLASS EVALUATIONS SUCCESS"
