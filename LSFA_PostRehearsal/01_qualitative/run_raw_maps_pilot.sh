#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../../LSFA/PatchCore"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/lsfa-step2-mpl}"
export PYTHONDONTWRITEBYTECODE=1
exec /home/fuuuu/miniconda3/envs/LSFA_4090/bin/python "$script_dir/export_raw_maps.py" "$@"
