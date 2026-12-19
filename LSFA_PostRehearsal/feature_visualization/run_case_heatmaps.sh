#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/lsfa-feature-mpl}"
exec bash "$root/../05_v6_joint/launch.sh" ../feature_visualization/compare_heatmaps.py "$@"
