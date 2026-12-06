#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

ROOT="$(pwd)"
TRAIN="$ROOT/../Adaptation/experiments/v6_convergence"
CKPT="$ROOT/../Adaptation/savemodelnew"
FINAL_EVAL="$ROOT/experiments/v6_convergence_evaluation"
EXP="$ROOT/experiments/v6_epoch_analysis"

mkdir -p "$EXP"

classes=(potato tire foam)
indices=(7 9 5)
epochs=(0 1 4 9 14 19)

# Preflight: validate all checkpoints before evaluation.
declare -A run_ids

for i in "${!classes[@]}"; do

    cls="${classes[$i]}"

    test -f "$TRAIN/$cls/SUCCESS"
    test -s "$TRAIN/$cls/final_checkpoint.pkl"

    final="$TRAIN/$cls/final_checkpoint.pkl"

    matches=()

    for candidate in \
        "$CKPT"/epoch19_v6_convergence_"${cls}"_*.pkl
    do
        [[ -f "$candidate" ]] || continue

        if cmp -s "$candidate" "$final"; then
            matches+=("$candidate")
        fi
    done

    if [[ "${#matches[@]}" -ne 1 ]]; then
        echo "ERROR: Cannot uniquely identify run: $cls"
        exit 1
    fi

    name="$(basename "${matches[0]}")"

    run_id="${name#epoch19_v6_convergence_${cls}_}"
    run_id="${run_id%.pkl}"

    run_ids["$cls"]="$run_id"

    for epoch in $(seq 0 19); do
        test -s \
            "$CKPT/epoch${epoch}_v6_convergence_${cls}_${run_id}.pkl"
    done

    test -f "$FINAL_EVAL/$cls/SUCCESS"
    test -s "$FINAL_EVAL/$cls/metrics.txt"

    echo "Verified: $cls, Run ID: $run_id, 20 checkpoints"

done

echo "===== PREFLIGHT SUCCESS ====="

for i in "${!classes[@]}"; do

    cls="${classes[$i]}"
    idx="${indices[$i]}"
    run_id="${run_ids[$cls]}"

    for epoch in "${epochs[@]}"; do

        WEIGHT="$CKPT/epoch${epoch}_v6_convergence_${cls}_${run_id}.pkl"

        OUT="$EXP/$cls/epoch${epoch}"

        mkdir -p "$OUT"

        hash="$(sha256sum "$WEIGHT" | awk '{print $1}')"

        if [[ -f "$OUT/SUCCESS" &&
              -s "$OUT/metrics.txt" &&
              -f "$OUT/checkpoint.sha256" ]]; then

            if [[ "$(cat "$OUT/checkpoint.sha256")" == "$hash" ]]; then
                echo "SKIP: $cls epoch $epoch"
                continue
            fi
        fi

        rm -f "$OUT/SUCCESS"

        echo ""
        echo "========================================"
        echo "Category: $cls"
        echo "Epoch: $epoch"
        echo "Weight: $WEIGHT"
        echo "========================================"

        if [[ "$epoch" -eq 19 ]]; then

            cp "$FINAL_EVAL/$cls/metrics.txt" "$OUT/"

            echo "Reused existing final evaluation."

        else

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
                --epoch "$epoch" \
                --max_sample 400 \
                --caption "v6_epoch_analysis_${cls}_${epoch}" \
                --weightpath "$WEIGHT" \
                --accfile "$OUT/acc.txt" \
                2>&1 | tee "$OUT/evaluation.log"

            grep -E \
                "Class: ${cls},.*Image ROCAUC:" \
                "$OUT/evaluation.log" \
                | tail -n 1 > "$OUT/metrics.txt"

            cp results/image_rocauc_results.md "$OUT/"
            cp results/pixel_rocauc_results.md "$OUT/"
            cp results/aupro_results.md "$OUT/"

        fi

        test -s "$OUT/metrics.txt"

        printf '%s\n' "$hash" > "$OUT/checkpoint.sha256"

        touch "$OUT/SUCCESS"

        echo "SUCCESS: $cls epoch $epoch"

    done
done

echo "===== V6 EPOCH ANALYSIS: ALL SUCCESS ====="
