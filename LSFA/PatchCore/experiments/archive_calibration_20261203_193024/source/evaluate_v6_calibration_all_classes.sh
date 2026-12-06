#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

ROOT="experiments/v6_calibration"

TRAIN="../Adaptation/experiments/v6_convergence"

mkdir -p "$ROOT"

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

for idx in "${!classes[@]}"; do

    cls="${classes[$idx]}"

    OUT="$ROOT/$cls"

    WEIGHT="$TRAIN/$cls/final_checkpoint.pkl"

    mkdir -p "$OUT"

    test -s "$WEIGHT"

    HASH="$(sha256sum "$WEIGHT" | awk '{print $1}')"

    # Skip completed experiments with matching checkpoint.
    if [[ -f "$OUT/SUCCESS" &&
          -s "$OUT/metrics.csv" &&
          -s "$OUT/validation_scores.csv" &&
          -s "$OUT/test_scores.csv" &&
          -s "$OUT/calibration_parameters.json" ]] &&
          grep -qF "$HASH" "$OUT/metrics.csv"; then

        echo "SKIP: $cls (Already completed)"
        continue

    fi

    rm -f "$OUT/SUCCESS"

    echo ""
    echo "======================================"
    echo "Category: $cls"
    echo "Class Index: $idx"
    echo "======================================"

    CUDA_VISIBLE_DEVICES=0 \
    PYTHONFAULTHANDLER=1 \
    /usr/bin/time -v \
    python -u -X faulthandler \
        evaluate_v6_calibration.py \
        --classname "$idx" \
        2>&1 | tee "$OUT/run.log"

    test -f "$OUT/SUCCESS"
    test -s "$OUT/metrics.csv"

    echo "SUCCESS: $cls"

done

echo ""
echo "===== ALL CLASS CALIBRATION SUCCESS ====="
