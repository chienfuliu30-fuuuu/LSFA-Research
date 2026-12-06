#!/usr/bin/env bash

set -euo pipefail

cd "$HOME/workspace/LSFA_REPRO_R1/PatchCore"

export LSFA_DATASET_ROOT="$HOME/workspace/datasets/mvtec3d_preprocessed"
export LSFA_R1_SKIP_TEST_CACHE=1
export MPLBACKEND=Agg
export CUDA_VISIBLE_DEVICES=0

ADAPT="$HOME/workspace/LSFA_REPRO_R1/Adaptation"

evaluate_config() {

    local EXP="$1"

    local RUN
    RUN=$(cat "$ADAPT/experiments/lr_search/$EXP/latest_run.txt")

    local TRAIN_DIR="$ADAPT/$RUN"

    local RUN_ID
    RUN_ID=$(basename "$RUN")

    local WEIGHT="$TRAIN_DIR/final_checkpoint.pkl"

    test -f "$TRAIN_DIR/SUCCESS"
    test -f "$WEIGHT"

    (
        cd "$ADAPT"
        sha256sum -c "$TRAIN_DIR/checkpoints.sha256"
    )

    local WEIGHT_HASH
    WEIGHT_HASH=$(sha256sum "$WEIGHT" | awk '{print $1}')

    local ROOT="experiments/lr_search_evaluation/$EXP/$RUN_ID"

    mkdir -p "$ROOT"

    for IDX in 0 1 2 3 4 5 6 7 8 9; do

        case "$IDX" in
            0) CLS=bagel ;;
            1) CLS=cable_gland ;;
            2) CLS=carrot ;;
            3) CLS=cookie ;;
            4) CLS=dowel ;;
            5) CLS=foam ;;
            6) CLS=peach ;;
            7) CLS=potato ;;
            8) CLS=rope ;;
            9) CLS=tire ;;
        esac

        OUT="$ROOT/$CLS"

        mkdir -p "$OUT"

        if [[ -f "$OUT/SUCCESS" ]] \
           && [[ -s "$OUT/metrics.txt" ]] \
           && [[ -f "$OUT/checkpoint.sha256" ]] \
           && [[ "$(cat "$OUT/checkpoint.sha256")" == "$WEIGHT_HASH" ]]; then

            echo "SKIP: $EXP / $CLS"
            continue
        fi

        rm -f "$OUT/SUCCESS"

        echo "===================================="
        echo "Experiment: $EXP"
        echo "Category: $CLS"
        echo "Checkpoint: $WEIGHT"
        echo "===================================="

        /usr/bin/time -v \
        python -u -X faulthandler main.py \
            --method_name DINO+Point_MAE \
            --memory_bank multiple \
            --rgb_backbone_name vit_base_patch8_224_dino \
            --xyz_backbone_name Point_MAE \
            --group_size 128 \
            --num_group 1024 \
            --classname "$IDX" \
            --epoch 1 \
            --max_sample 400 \
            --caption "lr_${EXP}" \
            --weightpath "$WEIGHT" \
            --accfile "$OUT/acc.txt" \
            2>&1 | tee "$OUT/evaluation.log"

        grep -E "Class: ${CLS},.*Image ROCAUC:" \
            "$OUT/evaluation.log" \
            | tail -n 1 > "$OUT/metrics.txt"

        test -s "$OUT/metrics.txt"

        echo "$WEIGHT_HASH" > "$OUT/checkpoint.sha256"

        touch "$OUT/SUCCESS"

        cat "$OUT/metrics.txt"

    done

    echo "$EXP FULL EVALUATION SUCCESS"
}

case "${1:-all}" in
    H1)
        evaluate_config H1
        ;;
    H2)
        evaluate_config H2
        ;;
    all)
        evaluate_config H1
        evaluate_config H2
        ;;
    *)
        echo "Usage: $0 {H1|H2|all}"
        exit 1
        ;;
esac

