#!/usr/bin/env bash

set -euo pipefail

cd "$HOME/workspace/LSFA_REPRO_R1/Adaptation"

MODE="${1:-}"

case "$MODE" in
    with_swap|without_swap) ;;
    *)
        echo "Usage: $0 {with_swap|without_swap}"
        exit 1
        ;;
esac

SWAP_KB=$(awk '/^SwapTotal:/ {print $2}' /proc/meminfo)

if [[ "$MODE" == "with_swap" && "$SWAP_KB" -eq 0 ]]; then
    echo "ERROR: Swap is disabled"
    exit 1
fi

if [[ "$MODE" == "without_swap" && "$SWAP_KB" -ne 0 ]]; then
    echo "ERROR: Swap is still enabled"
    exit 1
fi

RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
OUT="experiments/swap_benchmark/$MODE/$RUN_ID"

mkdir -p "$OUT" savemodelnew

echo "===== SWAP BENCHMARK ====="
echo "Mode: $MODE"
echo "Output: $OUT"

# Record initial system state.

free -h > "$OUT/memory_before.txt"
cat /proc/meminfo > "$OUT/meminfo_before.txt"
cat /proc/swaps > "$OUT/swaps.txt"
cat /proc/sys/vm/swappiness > "$OUT/swappiness.txt"
getconf PAGESIZE > "$OUT/page_size.txt"

grep -E '^(pswpin|pswpout) ' \
    /proc/vmstat > "$OUT/swap_before.txt"

nvidia-smi > "$OUT/gpu_before.txt"

sha256sum \
    train_r2c_rotation.py \
    engine_fusion_pretrain_r2c.py \
    fusion_pretrain_r1_ifc.py \
    models/models_r1_sdpa.py \
    utils/lr_sched.py \
    data/mvtec3d.py \
    > "$OUT/source.sha256"

# Monitor RAM, swap and I/O during training.

vmstat 2 > "$OUT/vmstat.log" &
VMSTAT_PID=$!

trap 'kill "$VMSTAT_PID" 2>/dev/null || true' EXIT

# Run the same H1 configuration.

STATUS=0

CUDA_VISIBLE_DEVICES=0 \
CUDA_LAUNCH_BLOCKING=1 \
TORCH_SHOW_CPP_STACKTRACES=1 \
/usr/bin/time \
    -o "$OUT/timing.txt" \
    -f 'Elapsed_seconds=%e\nPeak_CPU_RSS_KiB=%M\nExit_status=%x' \
python -u -X faulthandler \
    train_r2c_rotation.py \
    --batch_size 8 \
    --accum_iter 16 \
    --lr 0.0001 \
    --epochs 100 \
    --warmup_epochs 1 \
    --min_lr 0 \
    --classname 0 \
    --seed 0 \
    --output_dir "$OUT" \
    --log_dir "$OUT/tensorboard" \
    --savename "_swap_${MODE}_${RUN_ID}.pkl" \
    2>&1 | tee "$OUT/training.log" || STATUS=$?

# Record final system state even if training fails.

kill "$VMSTAT_PID" 2>/dev/null || true
wait "$VMSTAT_PID" 2>/dev/null || true
trap - EXIT

free -h > "$OUT/memory_after.txt"
cat /proc/meminfo > "$OUT/meminfo_after.txt"

grep -E '^(pswpin|pswpout) ' \
    /proc/vmstat > "$OUT/swap_after.txt"

nvidia-smi > "$OUT/gpu_after.txt"

echo "$STATUS" > "$OUT/exit_status.txt"

echo "$OUT" > "experiments/swap_benchmark/$MODE/latest_run.txt"

if [[ "$STATUS" -eq 0 ]]; then

    cp "savemodelnew/epoch0_swap_${MODE}_${RUN_ID}.pkl" \
        "$OUT/epoch0.pkl"

    cp "savemodelnew/epoch1_swap_${MODE}_${RUN_ID}.pkl" \
        "$OUT/epoch1.pkl"

    sha256sum "$OUT/"*.pkl > "$OUT/checkpoints.sha256"

    touch "$OUT/SUCCESS"

    echo "SWAP BENCHMARK SUCCESS"

else

    echo "SWAP BENCHMARK FAILED"
    echo "Exit status: $STATUS"

fi

cat "$OUT/timing.txt"

exit "$STATUS"
