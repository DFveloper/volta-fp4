#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/volta-fp4/fp8-backport"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Select benchmark GPU first}"

OUT=$(mktemp -d "$PWD/fp8_mainloop.XXXXXX")
OVERLAY="$HOME/volta-fp8/early-sts-4-6"

test -f "$OVERLAY/cutlass/gemm/threadblock/mma_pipelined.h"

FLAGS=(
    -O3 -std=c++17 -arch=sm_70
    --expt-relaxed-constexpr
    -I../cutlass/include
    -I../cutlass/tools/util/include
    -I"$HOME/volta-fp8"
    -DBM=128 -DBN=128 -DBK=32
    -DWM=64 -DWN=64
    -lineinfo -Xptxas=-v
)

for LAYOUT in warp8 kmajor; do
    for PIPE in stock early_sts; do

        D="$OUT/${LAYOUT}_${PIPE}"
        mkdir -p "$D"

        SRC="bench_cutlass_fp4_${LAYOUT}.cu"
        EXTRA=()

        if [[ "$PIPE" == early_sts ]]; then
            EXTRA=(-I"$OVERLAY")
        fi

        echo "===== BUILD $LAYOUT / $PIPE ====="

        nvcc -M "${EXTRA[@]}" "${FLAGS[@]}" "$SRC" \
            > "$D/deps.txt"

        grep 'mma_pipelined.h' "$D/deps.txt"

        if [[ "$PIPE" == early_sts ]]; then
            grep -Fq "$OVERLAY/cutlass/gemm/threadblock/mma_pipelined.h" \
                "$D/deps.txt"
        fi

        nvcc "${EXTRA[@]}" "${FLAGS[@]}" \
            "$SRC" -lcublas -o "$D/bench" \
            > "$D/build.log" 2>&1 || {
                tail -n 40 "$D/build.log"
                exit 1
            }

        grep -E 'Used [0-9]+ registers|spill' \
            "$D/build.log"

        cuobjdump --dump-sass "$D/bench" \
            > "$D/kernel.sass"

        awk '/Function :/ {
            active=($0 ~ /cutlass.*Kernel/)
        } active' "$D/kernel.sass" \
            > "$D/gemm.sass"

        test -s "$D/gemm.sass"

        for OP in R2P P2R LDG STS LDS BAR HMMA; do
            printf "%-8s " "$OP"
            grep -cE "\b$OP\b" "$D/gemm.sass" || true
        done

        # Pipeline startup, steady state and drain.
        for K in 128 256 384 4096; do
            "$D/bench" 256 256 "$K" 10 \
                > "$D/check_k${K}.log" 2>&1

            grep 'Correctness' "$D/check_k${K}.log"
            grep -q 'Correctness: PASS' \
                "$D/check_k${K}.log"
        done
    done
done

for ROUND in 1 2 3; do
    for M in 512 1024 2048 4096; do
        for MODE in warp8_stock warp8_early_sts \
                    kmajor_stock kmajor_early_sts; do

            D="$OUT/$MODE"

            echo "===== $MODE M=$M R=$ROUND ====="

            "$D/bench" "$M" 4096 4096 100 \
                > "$D/m${M}_r${ROUND}.log" 2>&1

            grep -E '^CUTLASS |^cuBLAS |Correctness' \
                "$D/m${M}_r${ROUND}.log"
        done
    done
done

echo "Results: $OUT"
