#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 2 || $# -gt 3 || ! "$1" =~ ^INF(1|2|7)$ || ! "$2" =~ ^(bagel|cable_gland|carrot|cookie|dowel|foam|peach|potato|rope|tire)$ || ( $# -eq 3 && "$3" != "--retry" ) ]]; then
    echo "Usage: bash run_inference_ablation.sh INF1|INF2|INF7 CATEGORY [--retry]" >&2
    exit 2
fi
variant="$1"
category="$2"
output="$script_dir/inference/$variant/$category"
mkdir -p -- "$(dirname -- "$output")"
exec 9>"$output.lock"
flock -n 9 || { echo "Run already active: $variant/$category" >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/lsfa-step5-mpl}"
runner=(conda run --no-capture-output -n LSFA_4090 python -u "$script_dir/evaluate_pending.py"
        --variant "$variant" --category "$category" --output "$output")
if [[ -e "$output" || -e "$output.log" ]]; then
    if "${runner[@]}" --verify-only; then
        exit 0
    fi
    if [[ "${3:-}" != "--retry" ]]; then
        echo "Prior run is incomplete or changed. Use --retry to preserve it and start a fresh run." >&2
        exit 1
    fi
    archive="$(mktemp -d "$output.attempt.XXXXXXXX")"
    if [[ -e "$output" ]]; then mv -- "$output" "$archive/run"; fi
    if [[ -e "$output.log" ]]; then mv -- "$output.log" "$archive/run.log"; fi
fi
"${runner[@]}" 2>&1 | tee -- "$output.log"
