#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python="${LSFA_PYTHON:-${HOME}/miniconda3/envs/LSFA_4090/bin/python}"
env_root="$(dirname -- "$(dirname -- "$python")")"
export PATH="$env_root/bin:$PATH"
if [[ -x "$env_root/bin/nvcc" ]]; then export CUDA_HOME="${CUDA_HOME:-$env_root}"; fi
export PYTHONDONTWRITEBYTECODE=1
entry="$1"
shift
exec "$python" -u "$script_dir/$entry" "$@"
