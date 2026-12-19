#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/volta-fp4/fp8-backport"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Select benchmark GPU first}"

OUT=$(mktemp -d "$PWD/compact_results.XXXXXX")

for CFG in \
    128:128:32:64:64 \
    128:128:32:32:64 \
    128:128:32:64:32 \
    64:128:32:32:64 \
    128:64:32:64:32 \
    64:64:32:32:32
do
    IFS=: read -r BM BN BK WM WN <<< "$CFG"

    for MODE in old compact; do

        SRC=bench_cutlass_fp4.cu

        if [[ "$MODE" == compact ]]; then
            SRC=bench_cutlass_fp4_compact.cu
        fi

        D="$OUT/${CFG//:/_}/$MODE"
        mkdir -p "$D"

        echo "===== $CFG / $MODE ====="

        if ! nvcc -O3 -std=c++17 -arch=sm_70 \
            --expt-relaxed-constexpr \
            -I../cutlass/include \
            -I../cutlass/tools/util/include \
            -I"$HOME/volta-fp8" \
            -DBM="$BM" -DBN="$BN" -DBK="$BK" \
            -DWM="$WM" -DWN="$WN" \
            -Xptxas=-v \
            "$SRC" -lcublas \
            -o "$D/bench" \
            > "$D/build.log" 2>&1
        then
            echo "BUILD FAIL"
            tail -n 8 "$D/build.log"
            continue
        fi

        grep -E 'Used [0-9]+ registers|spill' \
            "$D/build.log"

        cuobjdump --dump-sass "$D/bench" \
            > "$D/kernel.sass"

        cuobjdump --dump-resource-usage "$D/bench" \
            > "$D/resources.txt"

        echo "R2P: $(grep -cE '\bR2P\b' \
            "$D/kernel.sass" || true)"

        echo "P2R: $(grep -cE '\bP2R\b' \
            "$D/kernel.sass" || true)"

        # Check partial tiles before benchmarking.
        if ! "$D/bench" 129 132 192 10 \
            > "$D/edge.log" 2>&1
        then
            echo "CORRECTNESS FAIL"
            tail -n 8 "$D/edge.log"
            continue
        fi

        for M in 128 512 1024 2048 4096; do
            "$D/bench" "$M" 4096 4096 100 \
                > "$D/m${M}.log" 2>&1

            grep -E \
                '^M=|^CUTLASS |^cuBLAS |Correctness' \
                "$D/m${M}.log"
        done
    done
done

echo "Results: $OUT"
