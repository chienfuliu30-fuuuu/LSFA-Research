#!/usr/bin/env bash

set -euo pipefail

cd "$HOME/workspace/LSFA_REPRO_R1/Adaptation"

mkdir -p experiments/lr_search savemodelnew

python -m py_compile \
    train_r2c_rotation.py \
    engine_fusion_pretrain_r2c.py

train_one_config() {

    local NAME="$1"
    local LR="$2"

    local RUN_ID
    RUN_ID=$(date +%Y%m%d_%H%M%S)

    local OUT="experiments/lr_search/${NAME}/${RUN_ID}"

    mkdir -p "$OUT"

    echo "===================================="
    echo "Experiment: $NAME"
    echo "Learning Rate: $LR"
    echo "Output: $OUT"
    echo "===================================="

    printf "experiment=%s\nlearning_rate=%s\n" \
        "$NAME" "$LR" > "$OUT/config.txt"

    sha256sum \
        train_r2c_rotation.py \
        engine_fusion_pretrain_r2c.py \
        fusion_pretrain_r1_ifc.py \
        models/models_r1_sdpa.py \
        utils/lr_sched.py \
        data/mvtec3d.py \
        > "$OUT/source.sha256"

    CUDA_VISIBLE_DEVICES=0 \
    CUDA_LAUNCH_BLOCKING=1 \
    TORCH_SHOW_CPP_STACKTRACES=1 \
    /usr/bin/time -v \
    python -u -X faulthandler \
        train_r2c_rotation.py \
        --batch_size 8 \
        --accum_iter 16 \
        --lr "$LR" \
        --epochs 100 \
        --warmup_epochs 1 \
        --min_lr 0 \
        --classname 0 \
        --seed 0 \
        --output_dir "$OUT" \
        --log_dir "$OUT/tensorboard" \
        --savename "_${NAME}_${RUN_ID}.pkl" \
        2>&1 | tee "$OUT/training.log"

    cp "savemodelnew/epoch0_${NAME}_${RUN_ID}.pkl" \
        "$OUT/epoch0.pkl"

    cp "savemodelnew/epoch1_${NAME}_${RUN_ID}.pkl" \
        "$OUT/epoch1.pkl"

    cp "$OUT/epoch1.pkl" \
        "$OUT/final_checkpoint.pkl"

    sha256sum "$OUT/"*.pkl \
        > "$OUT/checkpoints.sha256"

    sha256sum -c "$OUT/checkpoints.sha256"

    echo "$OUT" \
        > "experiments/lr_search/${NAME}/latest_run.txt"

    touch "$OUT/SUCCESS"

    echo "$NAME TRAINING SUCCESS"
}

case "${1:-all}" in
    H1)
        train_one_config H1 0.0001
        ;;
    H2)
        train_one_config H2 0.0006
        ;;
    all)
        train_one_config H1 0.0001
        train_one_config H2 0.0006
        ;;
    *)
        echo "Usage: $0 {H1|H2|all}"
        exit 1
        ;;
esac

