#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -gt 1 ]]; then
    echo "Usage: bash train_all_mem.sh [OUTPUT_ROOT]" >&2
    exit 2
fi
output_root="${1:-$script_dir/training}"
mkdir -p -- "$output_root"
# Lock the directory inode across wrapper processes, without replacing a lock file.
exec 9<"$output_root"
flock -n 9 || { echo "Another launcher holds $output_root" >&2; exit 1; }

failed=()
for variant in MEM{0..5}; do
    run="$output_root/$variant"
    log="$output_root/$variant.log"
    if [[ -e "$run" || -e "$log" ]]; then
        if python3 "$script_dir/verify_training.py" "$variant" "$run"; then
            echo "[SKIP] $variant verified"
        else
            echo "[INCOMPLETE] $variant — existing output retained at $run and $log" >&2
            failed+=("$variant")
        fi
        continue
    fi

    echo "[START] $variant → $run"
    # The log is a sibling because train_mem.sh creates and owns the run directory.
    if bash "$script_dir/train_mem.sh" "$variant" "$run" 2>&1 | tee -- "$log"; then
        if python3 "$script_dir/verify_training.py" "$variant" "$run"; then
            echo "[SUCCESS] $variant"
            continue
        fi
    fi
    echo "[FAILED] $variant — see $log" >&2
    failed+=("$variant")
done

if (( ${#failed[@]} )); then
    echo "Failed or incomplete: ${failed[*]}" >&2
    exit 1
fi
echo "MEM0–MEM5 complete."
