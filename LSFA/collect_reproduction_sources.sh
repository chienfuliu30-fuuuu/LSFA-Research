#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

OFFICIAL="../LSFA_OFFICIAL"
OUT="experiments/reproduction_audit"

mkdir -p "$OUT"

{
    echo "===== OFFICIAL COMMIT ====="

    git -C "$OFFICIAL" rev-parse HEAD

    files=(
        README.md
        Adaptation/fusion_pretrain.py
        Adaptation/engine_fusion_pretrain.py
        Adaptation/utils/lr_sched.py
        Adaptation/data/mvtec3d.py
        Adaptation/utils/misc.py
        PatchCore/models/feature_fusion.py
    )

    for file in "${files[@]}"; do

        echo ""
        echo "===== OFFICIAL: $file ====="

        if [[ -f "$OFFICIAL/$file" ]]; then
            cat "$OFFICIAL/$file"
        else
            echo "MISSING: $file"
        fi

    done

    echo ""
    echo "===== EXISTING SOURCE DIFFERENCES ====="

    cat "$OUT/source_diff.txt"

    echo ""
    echo "===== OFFICIAL VS ACTIVE V6 ====="

    diff -u \
        "$OFFICIAL/Adaptation/fusion_pretrain.py" \
        Adaptation/fusion_pretrain_v6.py \
        || {
            status=$?
            [[ "$status" -eq 1 ]] || exit "$status"
        }

    echo ""
    echo "===== OFFICIAL VS OPTIMIZED ENGINE ====="

    diff -u \
        "$OFFICIAL/Adaptation/engine_fusion_pretrain.py" \
        Adaptation/engine_fusion_pretrain_v5.py \
        || {
            status=$?
            [[ "$status" -eq 1 ]] || exit "$status"
        }

} > "$OUT/reproduction_source_audit.txt"

ls -lh "$OUT/reproduction_source_audit.txt"

echo "SOURCE COLLECTION SUCCESS"
