#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
launcher="$root/../05_v6_joint/launch.sh"
if [[ $# -gt 1 || ( $# -eq 1 && ! "$1" =~ ^LOSS[0-6]$ ) ]]; then
    echo "Usage: bash evaluate_all_loss.sh [LOSS0–LOSS6]" >&2
    exit 2
fi
variants=(LOSS0 LOSS1 LOSS2 LOSS3 LOSS4 LOSS5 LOSS6)
if (( $# == 1 )); then variants=("$1"); fi
mkdir -p "$root/evaluation"
exec 9>"$root/evaluation/.lock"
flock -n 9 || { echo "Loss evaluation already active." >&2; exit 1; }
python3 "$root/audit_step6.py"
classes=(bagel cable_gland carrot cookie dowel foam peach potato rope tire)
for variant in "${variants[@]}"; do
    if [[ "$variant" == LOSS5 ]]; then
        echo "LOSS5: verified Step 6 evaluation reused."
        continue
    fi
    pilot="$root/training/$variant"
    if [[ "$variant" != LOSS0 && ! -f "$pilot/SUCCESS" ]]; then
        echo "$variant training is incomplete." >&2
        exit 1
    fi
    for cls in "${classes[@]}"; do
        run="$root/evaluation/$variant/$cls"
        mkdir -p "$(dirname "$run")"
        if [[ -d "$run" && ! -f "$run/SUCCESS" ]]; then
            archive="$(mktemp -d "$run.attempt.XXXXXXXX")"
            mv -- "$run" "$archive/run"
            if [[ -f "$run.log" ]]; then mv -- "$run.log" "$archive/run.log"; fi
        fi
        if [[ "$variant" == LOSS0 ]]; then
            bash "$launcher" ../06_loss_ablation/evaluate_loss0.py "$cls" "$run" 2>&1 | tee -a "$run.log"
        else
            bash "$launcher" evaluate_joint.py "$pilot" "$cls" "$run" 2>&1 | tee -a "$run.log"
        fi
    done
done
python3 "$root/summarize_loss.py"
