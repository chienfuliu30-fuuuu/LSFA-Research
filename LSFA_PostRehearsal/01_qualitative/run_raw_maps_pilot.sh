#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../LSFA/PatchCore"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/lsfa-step2-mpl}"
export PYTHONDONTWRITEBYTECODE=1
exec conda run --no-capture-output -n LSFA_4090 python "$script_dir/export_raw_maps.py" "$@"
