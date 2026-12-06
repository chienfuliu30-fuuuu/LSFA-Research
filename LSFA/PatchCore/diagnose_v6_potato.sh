#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

ROOT="$(pwd)"
CKPT="$ROOT/../Adaptation/savemodelnew"
ANALYSIS="$ROOT/experiments/v6_epoch_analysis/potato"
EXP="$ROOT/experiments/v6_score_diagnostics/potato"

mkdir -p "$EXP"

for epoch in 1 19; do

    EXPECTED_HASH="$(cat \
        "$ANALYSIS/epoch${epoch}/checkpoint.sha256")"

    matches=()

    for file in \
        "$CKPT"/epoch"${epoch}"_v6_convergence_potato_*.pkl
    do
        [[ -f "$file" ]] || continue

        hash="$(sha256sum "$file" | awk '{print $1}')"

        if [[ "$hash" == "$EXPECTED_HASH" ]]; then
            matches+=("$file")
        fi
    done

    if [[ "${#matches[@]}" -ne 1 ]]; then
        echo "ERROR: Cannot identify checkpoint epoch $epoch"
        exit 1
    fi

    WEIGHT="${matches[0]}"
    OUT="$EXP/epoch${epoch}"

    mkdir -p "$OUT"

    if [[ -f "$OUT/SUCCESS" &&
          -s "$OUT/image_scores.csv" &&
          -s "$OUT/fuser_coefficients.csv" &&
          -f "$OUT/checkpoint.sha256" ]] &&
       [[ "$(cat "$OUT/checkpoint.sha256")" == "$EXPECTED_HASH" ]]
    then
        echo "SKIP: Epoch $epoch"
        continue
    fi

    rm -f "$OUT/SUCCESS"

    echo "===== Potato Epoch $epoch ====="
    echo "Weight: $WEIGHT"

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
        --classname 7 \
        --epoch "$epoch" \
        --max_sample 400 \
        --caption "v6_potato_diagnostics_${epoch}" \
        --weightpath "$WEIGHT" \
        --accfile "$OUT/acc.txt" \
        --score_diagnostics "$OUT" \
        2>&1 | tee "$OUT/evaluation.log"

    grep -E "Class: potato,.*Image ROCAUC:" \
        "$OUT/evaluation.log" \
        | tail -n 1 > "$OUT/metrics.txt"

    test -s "$OUT/metrics.txt"
    test -s "$OUT/image_scores.csv"
    test -s "$OUT/fuser_coefficients.csv"

    printf '%s\n' "$EXPECTED_HASH" \
        > "$OUT/checkpoint.sha256"

    touch "$OUT/SUCCESS"

    echo "SUCCESS: Epoch $epoch"

done

echo "===== POTATO DIAGNOSTICS: ALL SUCCESS ====="
