#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
output="$root/matched_exposure_training"
mkdir -p "$output"
exec 9>"$output/.lock"
flock -n 9 || { echo "Matched exposure training already active." >&2; exit 1; }
export PYTHONFAULTHANDLER=1
bash "$root/launch.sh" check_matched_resume.py "$output" 2>&1 | tee -a "$output/training.log"
if bash "$root/launch.sh" train_matched_exposure.py --output "$output" 2>&1 | tee -a "$output/training.log"; then
    echo "Matched exposure training finished."
else
    status=$?
    echo "Training failed (exit $status). Completed epoch checkpoints retained. See training.log." | tee -a "$output/training.log" >&2
    exit "$status"
fi
