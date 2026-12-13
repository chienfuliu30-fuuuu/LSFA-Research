#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
exec conda run --no-capture-output -n LSFA_4090 python -u "$script_dir/run_ablation.py" "$@"
