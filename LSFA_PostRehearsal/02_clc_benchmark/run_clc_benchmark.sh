#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
exec /home/fuuuu/miniconda3/envs/LSFA_4090/bin/python "$script_dir/benchmark_clc.py" "$@"
