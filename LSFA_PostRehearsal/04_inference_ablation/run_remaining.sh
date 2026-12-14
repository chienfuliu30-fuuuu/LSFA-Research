#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if (( $# > 1 )) || [[ -n "${1:-}" && ! "$1" =~ ^INF(1|2|7)$ ]]; then
    echo "Usage: bash run_remaining.sh [INF1|INF2|INF7]" >&2
    exit 2
fi
variants=(INF1 INF2 INF7)
if (( $# )); then variants=("$1"); fi
classes=(bagel cable_gland carrot cookie dowel foam peach potato rope tire)
for variant in "${variants[@]}"; do
    for category in "${classes[@]}"; do
        bash "$script_dir/run_inference_ablation.sh" "$variant" "$category" --retry
    done
done
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/lsfa-step5-mpl}"
conda run --no-capture-output -n LSFA_4090 python "$script_dir/summarize.py"
