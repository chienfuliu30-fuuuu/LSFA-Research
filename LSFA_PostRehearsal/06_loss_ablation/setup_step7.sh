#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
bash "$root/../05_v6_joint/launch.sh" ../06_loss_ablation/check_environment.py
