#!/usr/bin/env bash

set -e
set -o pipefail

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

mkdir -p logs savemodel

for id in {1..9}; do

    name="${classes[$id]}"

    echo "========================================"
    echo "Starting class $id: $name"
    echo "========================================"

    CUDA_VISIBLE_DEVICES=0 python -u fusion_pretrain.py \
        --accum_iter 16 \
        --lr 0.0003 \
        --batch_size 8 \
        --epochs 5 \
        --num_workers 0 \
        --seed 0 \
        --output_dir "./ssl_outputv2/$name" \
        --log_dir "./output_dir/$name" \
        --classname "$id" \
        2>&1 | tee "logs/${name}_epoch5_nograd.log"

    checkpoint="savemodel/modelrgb_vitbase_finetunewholenew_fcall_bnpointnewv${name}.pkl"

    if [ ! -s "$checkpoint" ]; then
        echo "ERROR: Checkpoint missing or empty: $name"
        exit 1
    fi

    echo "Completed: $name"
    ls -lh "$checkpoint"

done

echo "All remaining classes completed!"
