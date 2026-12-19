#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
launch="$root/../05_v6_joint/launch.sh"
if [[ $# -ne 0 && $# -ne 3 ]]; then
    echo "Usage: bash run_feature_visualization.sh [EVALUATION CHECKPOINT OUTPUT]" >&2
    exit 2
fi
if [[ $# -eq 3 ]]; then
    evaluation="$1"
    checkpoint="$2"
    output="$3"
else
    evaluation="$root/../06_loss_ablation/evaluation/LOSS3"
    checkpoint="$root/../06_loss_ablation/training/LOSS3/final_checkpoint.pkl"
    output="$root/loss3"
fi
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/lsfa-feature-mpl}"
bash "$launch" ../feature_visualization/analyze_errors.py --evaluation "$evaluation" --output "$output"
bash "$launch" ../feature_visualization/extract_features.py --checkpoint "$checkpoint" --output "$output"
