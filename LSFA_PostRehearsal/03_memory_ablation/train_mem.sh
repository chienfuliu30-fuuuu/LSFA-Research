#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# != 2 || ! "$1" =~ ^MEM[0-5]$ ]]; then
    echo "Usage: bash train_mem.sh MEM0|MEM1|MEM2|MEM3|MEM4|MEM5 NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
exec bash "$script_dir/run_memory_ablation.sh" train --variant "$1" --output "$2"
