#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/volta-fp4/fp8-backport"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Select benchmark GPU first}"

OUT=$(mktemp -d "$PWD/pair_results.XXXXXX")

FLAGS=(
    -O3 -std=c++17 -arch=sm_70
    --expt-relaxed-constexpr
    -I../cutlass/include
    -I../cutlass/tools/util/include
    -I"$HOME/volta-fp8"
    -DBM=128 -DBN=128 -DBK=32
    -DWM=64 -DWN=64
    -Xptxas=-v
)

# Verify cooperative lane mapping first.
nvcc "${FLAGS[@]}" \
    -DFP4_VERIFY_PAIR \
    bench_cutlass_fp4_pair32.cu \
    -lcublas -o "$OUT/verify_pair" \
    > "$OUT/verify_build.log" 2>&1 || {
        tail -n 40 "$OUT/verify_build.log"
        exit 1
    }

for SHAPE in \
    "128 128 64" \
    "129 132 192" \
    "256 256 256"
do
    "$OUT/verify_pair" $SHAPE 10
done

for MODE in old addr32 pair pair32; do
    D="$OUT/$MODE"
    mkdir -p "$D"

    SRC=bench_cutlass_fp4.cu
    if [[ "$MODE" != old ]]; then
        SRC="bench_cutlass_fp4_${MODE}.cu"
    fi

    echo "===== BUILD $MODE ====="

    nvcc "${FLAGS[@]}" "$SRC" \
        -lcublas -o "$D/bench" \
        > "$D/build.log" 2>&1 || {
            tail -n 40 "$D/build.log"
            exit 1
        }

    grep -E 'Used [0-9]+ registers|spill' \
        "$D/build.log"

    cuobjdump --dump-sass "$D/bench" \
        > "$D/kernel.sass"

    cuobjdump --dump-resource-usage "$D/bench" \
        > "$D/resources.txt"

    for OP in R2P P2R LDG SHFL IMAD ISETP HMMA; do
        echo "$OP: $(grep -cE "\b${OP}\b" \
            "$D/kernel.sass" || true)"
    done

    "$D/bench" 129 132 192 10 \
        > "$D/edge.log" 2>&1

    tail -n 1 "$D/edge.log"
done

for ROUND in 1 2 3; do
    for M in 512 1024 2048 4096; do
        for MODE in old addr32 pair pair32; do
            D="$OUT/$MODE"

            echo "===== $MODE M=$M R=$ROUND ====="

            "$D/bench" "$M" 4096 4096 100 \
                > "$D/m${M}_r${ROUND}.log" 2>&1

            grep -E '^CUTLASS |Correctness' \
                "$D/m${M}_r${ROUND}.log"
        done
    done
done

echo "Results: $OUT"
