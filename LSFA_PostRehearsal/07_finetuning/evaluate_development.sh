#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[[ $# == 1 && "$1" =~ ^lr[0-9.e+-]+_ep(2|5|10|20)$ ]] || { echo "Usage: bash evaluate_development.sh lr0.0001_ep2" >&2; exit 2; }
training="$root/training/$1"
output="$root/development/$1"
[[ -f "$training/SUCCESS" ]] || { echo "Training incomplete" >&2; exit 1; }
mkdir -p "$output"
exec 9>"$output/.lock"
flock -n 9 || { echo "Evaluation active" >&2; exit 1; }
for cls in bagel potato tire foam; do
    if [[ -d "$output/$cls" && ! -f "$output/$cls/SUCCESS" ]]; then
        archive="$(mktemp -d "$output/$cls.attempt.XXXXXXXX")"
        mv "$output/$cls" "$archive/run"
    fi
    conda run --no-capture-output -n LSFA_4090 python -u "$root/evaluate_development.py" "$training" "$cls" "$output/$cls" 2>&1 | tee -a "$output/$cls.log"
done
conda run --no-capture-output -n LSFA_4090 python "$root/development_score.py" "$output" "$output"
