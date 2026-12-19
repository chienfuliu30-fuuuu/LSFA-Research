#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace="$(cd -- "$script_dir/../.." && pwd)"
patchcore="$workspace/LSFA_REPRO_R1/PatchCore"
output="$script_dir/evaluation_bs8"
classes=(bagel cable_gland carrot cookie dowel foam peach potato rope tire)
variants=(MEM{0..5})
if [[ $# -gt 2 || ( $# -ge 1 && ! "$1" =~ ^MEM[0-5]$ ) ]]; then
    echo "Usage: bash evaluate_bs8.sh [MEM0–MEM5 [CATEGORY]]" >&2
    exit 2
fi
if (( $# >= 1 )); then variants=("$1"); fi
if (( $# == 2 )); then
    found=false
    for category in "${classes[@]}"; do [[ "$category" != "$2" ]] || found=true; done
    if ! "$found"; then echo "Unknown category: $2" >&2; exit 2; fi
fi
mkdir -p -- "$output"
exec 9>"$output/.lock"
flock -n 9 || { echo "Another Step 4 evaluation is active." >&2; exit 1; }
export LSFA_DATASET_ROOT="$workspace/datasets/mvtec3d_preprocessed"
export LSFA_R1_SKIP_TEST_CACHE=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/lsfa-step4-mpl}"
source_hash="$(
    cd "$patchcore"
    find . -maxdepth 1 -name '*.py' -print0 |
        sort -z | xargs -0 sha256sum
    find data feature_extractors models utils -name '*.py' -print0 |
        sort -z | xargs -0 sha256sum
    sha256sum checkpoints/pointmae_pretrain.pth
)"
for variant in "${variants[@]}"; do
    training="$script_dir/training_bs8/$variant"
    if [[ ! -f "$training/SUCCESS" ]]; then
        echo "[SKIP] $variant training incomplete" >&2
        continue
    fi
    conda run --no-capture-output -n LSFA_4090 python "$script_dir/train_bs8.py" "$variant" "$training" --verify-only
    read -r checkpoint_hash _ < "$training/checkpoint.sha256"
    for idx in "${!classes[@]}"; do
        category="${classes[idx]}"
        if (( $# == 2 )) && [[ "$category" != "$2" ]]; then continue; fi
        run="$output/$variant/$category"
        bn_hash="$(sha256sum < "$patchcore/checkpoints/bn_adapted/modelrgb_vitbase_finetunewholenew_fcall_bnpointnewv$category.pkl")"
        fingerprint="$(printf '%s\n' "$checkpoint_hash" "$variant" "$idx" "$source_hash" "$bn_hash" "$(sha256sum < "${BASH_SOURCE[0]}")" | sha256sum | cut -d' ' -f1)"
        if [[ -f "$run/SUCCESS" && -f "$run/metrics.txt" ]] &&
            [[ "$(cat "$run/SUCCESS")" == "$fingerprint $(sha256sum < "$run/metrics.txt" | cut -d' ' -f1)" ]]; then
            echo "[SKIP] $variant/$category verified"
            continue
        fi
        if [[ -e "$run" ]]; then
            archive="$(mktemp -d "$run.attempt.XXXXXXXX")"
            mv -- "$run" "$archive/run"
        fi
        mkdir -p -- "$run/results" "$run/pred_maps"
        ln -s -- "$patchcore/checkpoints" "$run/checkpoints"
        printf '%s\n' "$checkpoint_hash" > "$run/checkpoint.sha256"
        echo "[START] $variant/$category"
        (
            cd "$run"
            /usr/bin/time -v -o resources.txt \
                conda run --no-capture-output -n LSFA_4090 python -u "$patchcore/main.py" \
                --method_name DINO+Point_MAE --memory_bank multiple \
                --rgb_backbone_name vit_base_patch8_224_dino --xyz_backbone_name Point_MAE \
                --group_size 128 --num_group 1024 --classname "$idx" --epoch 1 --max_sample 400 \
                --caption r2c_rotation --weightpath "$training/final_checkpoint.pkl" --accfile ./acc.txt
        ) 2>&1 | tee -- "$run/evaluation.log"
        grep -E "^Class: $category,.*Image ROCAUC:.*Pixel ROCAUC:.*AU-PRO:" "$run/evaluation.log" > "$run/metrics.txt"
        printf '%s %s\n' "$fingerprint" "$(sha256sum < "$run/metrics.txt" | cut -d' ' -f1)" > "$run/SUCCESS"
    done
done
python3 - "$output" "${classes[@]}" <<'PY'
import csv
import re
import sys
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1])
classes = sys.argv[2:]
groups = {}
for index in range(6):
    variant = f"MEM{index}"
    groups[variant] = []
    for category in classes:
        path = root / variant / category
        if not (path / "SUCCESS").is_file():
            continue
        matches = re.search(r"Image ROCAUC:\s*([0-9.]+).*Pixel ROCAUC:\s*([0-9.]+).*AU-PRO:\s*([0-9.]+)",
                            (path / "metrics.txt").read_text())
        if matches is None:
            raise ValueError(f"Malformed metrics for {variant}/{category}")
        groups[variant].append((category, *(100 * float(v) for v in matches.groups()),
                                (path / "checkpoint.sha256").read_text().strip()))
with (root / "per_class.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["variant", "category", "i_auroc_pct", "p_auroc_pct", "aupro_pct", "checkpoint_sha256"])
    for name, rows in groups.items():
        writer.writerows((name, *row) for row in rows)
with (root / "summary.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["variant", "classes_evaluated", "macro_i_auroc_pct", "macro_p_auroc_pct", "macro_aupro_pct"])
    for name, rows in groups.items():
        averages = [round(mean(row[i] for row in rows), 4) for i in (1, 2, 3)] if len(rows) == len(classes) else ["TBD"] * 3
        writer.writerow([name, len(rows), *averages])
PY
