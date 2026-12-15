#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[[ $# -le 2 ]] || { echo "Usage: bash evaluate_pilot.sh [PILOT_DIRECTORY [EVALUATION_DIRECTORY]]" >&2; exit 2; }
pilot="${1:-$script_dir/pilot}"
output="${2:-$script_dir/evaluation}"
mkdir -p -- "$output"
exec 9>"$output/.lock"
flock -n 9 || { echo "Evaluation already active." >&2; exit 1; }
[[ -f "$pilot/SUCCESS" ]] || { echo "Pilot checkpoint is incomplete." >&2; exit 1; }
classes=(bagel cable_gland carrot cookie dowel foam peach potato rope tire)
for cls in "${classes[@]}"; do
    run="$output/$cls"
    if [[ -d "$run" && ! -f "$run/SUCCESS" ]]; then
        archive="$(mktemp -d "$run.attempt.XXXXXXXX")"
        mv -- "$run" "$archive/run"
        if [[ -f "$run.log" ]]; then mv -- "$run.log" "$archive/run.log"; fi
    fi
    bash "$script_dir/launch.sh" evaluate_joint.py "$pilot" "$cls" "$run" 2>&1 | tee -a -- "$run.log"
done
python3 - "$output" "${classes[@]}" <<'PY'
import csv,sys
from pathlib import Path
from statistics import mean
base=Path(sys.argv[1])
data=[]
for cls in sys.argv[2:]:
 with (base/cls/"metrics.csv").open(newline="") as f:
  data.append(next(csv.DictReader(f)))
fields=[k for k in data[0] if "_pct" in k or "_pp" in k]
for name,rows in [("per_class.csv",data),("macro.csv",[{k:mean(float(row[k]) for row in data) for k in fields}])]:
 with (base/name).open("w",newline="") as f:
  writer=csv.DictWriter(f,rows[0].keys());writer.writeheader();writer.writerows(rows)
PY
