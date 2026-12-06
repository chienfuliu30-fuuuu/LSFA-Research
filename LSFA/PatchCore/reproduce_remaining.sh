#!/usr/bin/env bash

set -euo pipefail

cd "$HOME/workspace/LSFA/PatchCore"

classes=(
    bagel
    cable_gland
    carrot
    cookie
    dowel
    foam
    peach
    potato
    rope
    tire
)

mkdir -p logs results pred_maps
mkdir -p experiments/paper_reproduction

# Check Markdown dependency
python -c "import pandas; import tabulate"

# Check Adapter checkpoint
test -f ../Adaptation/savemodelnew/epoch1_baseline_bs2.pkl

for i in {1..9}; do

    cls="${classes[$i]}"
    output="experiments/paper_reproduction/$cls"

    mkdir -p "$output"

    # Skip successfully completed classes
    if [ -f "$output/SUCCESS" ]; then
        echo "Skipping completed class: $cls"
        continue
    fi

    echo "========================================"
    echo "Class: $cls"
    echo "Class index: $i"
    echo "Start: $(date)"
    echo "========================================"

    MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=0 \
    /usr/bin/time -v python -u main.py \
        --method_name DINO+Point_MAE \
        --memory_bank multiple \
        --rgb_backbone_name vit_base_patch8_224_dino \
        --xyz_backbone_name Point_MAE \
        --group_size 128 \
        --num_group 1024 \
        --classname "$i" \
        --epoch 1 \
        --max_sample 400 \
        --caption paper_reproduction \
        --weightpath ../Adaptation/savemodelnew/epoch1_baseline_bs2.pkl \
        2>&1 | tee "logs/${cls}_reproduction.log"

    grep -E \
        "Class: ${cls},.*Image ROCAUC" \
        "logs/${cls}_reproduction.log" \
        > "$output/metrics.txt"

    cp results/image_rocauc_results.md "$output/"
    cp results/pixel_rocauc_results.md "$output/"
    cp results/aupro_results.md "$output/"

    cp "logs/${cls}_reproduction.log" "$output/"

    touch "$output/SUCCESS"

    echo "Completed: $cls"
    echo "End: $(date)"

done

echo "ALL REMAINING CLASSES COMPLETED"
