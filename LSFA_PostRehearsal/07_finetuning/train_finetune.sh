#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$root/training"
exec 9>"$root/training/.lock"
flock -n 9 || { echo "Fine-tuning already active" >&2; exit 1; }
export PYTHONFAULTHANDLER=1
python="${LSFA_PYTHON:-${HOME}/miniconda3/envs/LSFA_4090/bin/python}"
env_root="$(dirname -- "$(dirname -- "$python")")"
export PATH="$env_root/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
if [[ -x "$env_root/bin/nvcc" ]]; then export CUDA_HOME="${CUDA_HOME:-$env_root}"; fi
"$python" -u "$root/train_finetune.py" "$@" 2>&1 | tee -a "$root/training/launcher.log"
