#!/usr/bin/env bash

ROOT="$HOME/workspace/LSFA"

printf "%-16s %-15s %-15s\n" \
    "Category" "Training" "Evaluation"

for cls in \
    bagel cable_gland carrot cookie dowel \
    foam peach potato rope tire; do

    TRAIN="PENDING"
    EVAL="PENDING"

    if [[ -f "$ROOT/Adaptation/experiments/baseline_v5_A/$cls/TRAIN_SUCCESS" ]]; then
        TRAIN="DONE"
    fi

    if [[ -f "$ROOT/PatchCore/experiments/baseline_v5_A_evaluation/$cls/SUCCESS" ]]; then
        EVAL="DONE"
    fi

    printf "%-16s %-15s %-15s\n" \
        "$cls" "$TRAIN" "$EVAL"

done
