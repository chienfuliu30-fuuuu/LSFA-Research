#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
launcher="$root/../05_v6_joint/launch.sh"
if [[ $# -gt 1 || ( $# -eq 1 && ! "$1" =~ ^LOSS(1|2|3|4|6)$ ) ]]; then
    echo "Usage: bash train_all_loss.sh [LOSS1|LOSS2|LOSS3|LOSS4|LOSS6]" >&2
    exit 2
fi
variants=(LOSS1 LOSS2 LOSS3 LOSS4 LOSS6)
if (( $# == 1 )); then variants=("$1"); fi
mkdir -p "$root/training"
exec 9>"$root/training/.lock"
flock -n 9 || { echo "Loss training already active." >&2; exit 1; }
for variant in "${variants[@]}"; do
    run="$root/training/$variant"
    mkdir -p "$run"
    bash "$launcher" ../06_loss_ablation/train_loss.py "$variant" "$run" 2>&1 | tee -a "$run/training.log"
done
python3 "$root/summarize_loss.py"
