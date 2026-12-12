#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1

OUT=$(mktemp -d prefold_a_results.XXXXXX)

for shape in \
    "64 64 32 2" \
    "64 128 64 1"
do
    read -r BM BN BK U <<< "$shape"

    D="$OUT/m${BM}_n${BN}_k${BK}_u${U}"
    mkdir -p "$D"

    nvcc -O3 -std=c++17 -arch=sm_70 \
        -DBM="$BM" -DBN="$BN" -DBK="$BK" \
        -DWM=2 -DWN=2 \
        -DPIPE_BUFFERS=1 \
        -DK_UNROLL="$U" \
        -DGROUP_M=2 \
        -DMIN_BLOCKS=0 \
        -lineinfo -Xptxas=-v \
        gemm_prefold_a.cu -o "$D/bench" \
        2>&1 | tee "$D/build.log"

    cuobjdump --dump-resource-usage \
        "$D/bench" > "$D/resources.txt"

    cuobjdump --dump-sass \
        "$D/bench" > "$D/bench.sass"

    # Boundary correctness
    "$D/bench" 24 96 80
    "$D/bench" 152 160 112

    for M in 128 1024 4096; do
        for R in 1 2 3; do
            echo "===== $D M=$M ROUND=$R ====="

            "$D/bench" "$M" 4096 4096 \
                | tee "$D/m${M}_r${R}.log"
        done
    done
done

echo "Results: $OUT"
