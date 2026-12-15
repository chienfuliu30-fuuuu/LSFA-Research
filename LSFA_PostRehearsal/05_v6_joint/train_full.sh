#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[[ $# -le 1 ]] || { echo "Usage: bash train_full.sh [OUTPUT_DIRECTORY]" >&2; exit 2; }
output="${1:-$script_dir/full_training}"
runner=(bash "$script_dir/launch.sh" train_full.py --output "$output")
"${runner[@]}" --check-only
mkdir -p -- "$output"
exec 9>"$output/.lock"
flock -n 9 || { echo "Training already active in this directory." >&2; exit 1; }
"${runner[@]}" 2>&1 | tee -a -- "$output/training.log"
