#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/volta-fp4/fp8-backport"

export CUDA_VISIBLE_DEVICES=GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92

OUT=$(mktemp -d "$PWD/r2p_results.XXXXXX")

FLAGS=(
    -O3 -std=c++17 -arch=sm_70
    --expt-relaxed-constexpr
    -I"$HOME/volta-fp8/early-sts-4-6"
    -I../cutlass/include
    -I../cutlass/tools/util/include
    -I"$HOME/volta-fp8"
    -DBM=128 -DBN=128 -DBK=32
    -DWM=64 -DWN=64
    -lineinfo -Xptxas=-v
)

for MODE in 0 1; do
    D="$OUT/mode_$MODE"
    mkdir -p "$D"

    echo "===== BUILD R2P_MODE=$MODE ====="

    nvcc "${FLAGS[@]}" \
        -DFP4_R2P_MODE="$MODE" \
        bench_cutlass_fp4_r2p.cu \
        -lcublas -o "$D/bench" \
        > "$D/build.log" 2>&1 || {
            tail -n 40 "$D/build.log"
            exit 1
        }

    grep -E 'Used [0-9]+ registers|spill' \
        "$D/build.log"

    cuobjdump --dump-sass "$D/bench" |
        awk '/Function :/ {
            active=($0 ~ /cutlass.*Kernel/)
        } active' > "$D/gemm.sass"

    for OP in R2P P2R ISETP LOP3 LDG HMMA; do
        printf "%-8s " "$OP"
        grep -cE "\b$OP\b" "$D/gemm.sass" || true
    done

    grep -n -B 6 -A 12 \
        -E '\bR2P\b' "$D/gemm.sass" || true

    for SHAPE in \
        "128 128 128" \
        "129 132 384" \
        "255 260 256" \
        "512 4096 4096"
    do
        echo "Check: $SHAPE"

        "$D/bench" $SHAPE 10 > "$D/check.log" 2>&1

        grep 'Correctness' "$D/check.log"
        grep -q 'Correctness: PASS' "$D/check.log"
    done
done

# Include existing aligned fast path.
BASE="$PWD/fp8_mainloop.0tdSyW/kmajor_early_sts/bench"

for ROUND in 1 2 3; do
    for M in 512 1024 2048 4096; do
        for MODE in aligned mode_0 mode_1; do

            BIN="$OUT/$MODE/bench"

            if [[ "$MODE" == aligned ]]; then
                BIN="$BASE"
            fi

            echo "===== $MODE M=$M R=$ROUND ====="

            "$BIN" "$M" 4096 4096 100 |
                tee "$OUT/${MODE}_m${M}_r${ROUND}.log" |
                grep -E '^CUTLASS |^cuBLAS |Correctness'
        done
    done
done

echo "Results: $OUT"
