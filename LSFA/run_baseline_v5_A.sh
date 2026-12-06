#!/usr/bin/env bash

set -euo pipefail

cd "$HOME/workspace/LSFA"

echo "Experiment started: $(date)"

bash Adaptation/train_v5_A_all_classes.sh

bash PatchCore/evaluate_v5_A_all_classes.sh

echo "Experiment finished: $(date)"

echo "BASELINE V5-A ALL CLASSES: SUCCESS"

