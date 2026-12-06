#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$(realpath "$0")")"

ROOT="$PWD"

echo "V6-Convergence experiment started: $(date)"

# Stage 1: Stress Test
cd "$ROOT/Adaptation"

mkdir -p logs/v6_convergence

RUN_ID="$(date +%Y%m%d_%H%M%S)"

LSFA_QUEUE_DIR="$ROOT/Adaptation/experiments/v6_convergence/stress/$RUN_ID/queues" \
CUDA_VISIBLE_DEVICES=0 \
PYTHONFAULTHANDLER=1 \
/usr/bin/time -v \
python -u -X faulthandler stress_test_v6_convergence.py \
    2>&1 | tee "logs/v6_convergence/stress_${RUN_ID}.log"

echo "Stress Test completed."

# Stage 2: Training
bash train_v6_convergence_all_classes.sh

# Stage 3: Evaluation
cd "$ROOT/PatchCore"

bash evaluate_v6_convergence_all_classes.sh

echo ""
echo "========================================"
echo "V6-CONVERGENCE FULL EXPERIMENT: SUCCESS"
echo "Experiment finished: $(date)"
echo "========================================"

