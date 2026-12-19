#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
output="$root/training_bs8"
variants=(MEM{0..5})
if (( $# )); then variants=("$@"); fi
for variant in "${variants[@]}"; do
    [[ "$variant" =~ ^MEM[0-5]$ ]] || { echo "Invalid variant: $variant" >&2; exit 2; }
done
mkdir -p "$output"
exec 9<"$output"
flock -n 9 || { echo "BS8 training already active" >&2; exit 1; }
failed=()
for variant in "${variants[@]}"; do
    run="$output/$variant"
    log="$output/$variant.log"
    if [[ -e "$run" || -e "$log" ]]; then
        if conda run --no-capture-output -n LSFA_4090 python "$root/train_bs8.py" "$variant" "$run" --verify-only; then
            echo "[SKIP] $variant verified"
        else
            echo "[INCOMPLETE] $variant: existing artifacts retained" >&2
            failed+=("$variant")
        fi
        continue
    fi
    if conda run --no-capture-output -n LSFA_4090 python -u "$root/train_bs8.py" "$variant" "$run" 2>&1 | tee "$log"; then
        echo "[SUCCESS] $variant"
    else
        failed+=("$variant")
    fi
done
if (( ${#failed[@]} )); then
    echo "Failed or incomplete: ${failed[*]}" >&2
    exit 1
fi
