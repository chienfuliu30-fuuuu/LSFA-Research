#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[[ $# -le 1 ]] || { echo "Usage: bash train_pilot.sh [OUTPUT_DIRECTORY]" >&2; exit 2; }
output="${1:-$script_dir/pilot}"
mkdir -p -- "$output"
exec 9>"$output/.lock"
flock -n 9 || { echo "Pilot already active." >&2; exit 1; }
bash "$script_dir/launch.sh" joint.py pilot --output "$output" 2>&1 | tee -a -- "$output/training.log"
