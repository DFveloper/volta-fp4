#!/usr/bin/env bash
set -euo pipefail

GPU="${CUDA_VISIBLE_DEVICES:-1}"
NVCC="${NVCC:-nvcc}"

for shape in \
    "16 64" \
    "32 32" \
    "32 64" \
    "16 128" \
    "64 32" \
    "32 128"
do
    read -r BM BN <<< "$shape"

    for BK in 32 64 128; do

        D="tile_results/m${BM}_n${BN}_k${BK}"
        mkdir -p "$D"

        echo
        echo "===== TILE $BM x $BN x $BK ====="

        "$NVCC" \
            -O3 -std=c++17 -arch=sm_70 \
            -DBM="$BM" \
            -DBN="$BN" \
            -DBK="$BK" \
            -DK_UNROLL=2 \
            -Xptxas=-v \
            gemm_tiled.cu \
            -o "$D/bench" \
            > "$D/build.log" 2>&1

        cuobjdump --dump-resource-usage \
            "$D/bench" > "$D/resources.txt"

        for M in 128 1024 4096; do

            CUDA_VISIBLE_DEVICES="$GPU" \
                "$D/bench" "$M" 4096 4096 \
                | tee "$D/result_${M}.log"

        done
    done
done
