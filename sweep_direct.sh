#!/usr/bin/env bash
set -euo pipefail

GPU="${CUDA_VISIBLE_DEVICES:-1}"

for shape in \
    "16 64 2 2" \
    "32 64 2 2" \
    "64 64 2 2" \
    "32 32 4 1" \
    "32 64 4 2" \
    "16 128 2 4" \
    "8 128 1 4"
do
    read -r BM BN WM WN <<< "$shape"

    for U in 1 2 4; do

        D="direct_results/m${BM}_n${BN}_wm${WM}_wn${WN}_u${U}"

        mkdir -p "$D"

        echo
        echo "===== $D ====="

        if ! nvcc \
            -O3 -std=c++17 -arch=sm_70 \
            -DBM="$BM" -DBN="$BN" -DBK=32 \
            -DWM="$WM" -DWN="$WN" \
            -DPIPE_BUFFERS=1 \
            -DK_UNROLL="$U" \
            -DGROUP_M=1 \
            -DMIN_BLOCKS=0 \
            -lineinfo -Xptxas=-v \
            gemm_direct.cu -o "$D/bench" \
            2>&1 | tee "$D/build.log"
        then
            continue
        fi

        cuobjdump --dump-resource-usage \
            "$D/bench" > "$D/resources.txt"

        cuobjdump --dump-sass \
            "$D/bench" > "$D/bench.sass"

        CUDA_VISIBLE_DEVICES="$GPU" \
            "$D/bench" 24 96 80

        CUDA_VISIBLE_DEVICES="$GPU" \
            "$D/bench" 152 160 80

        for M in 128 1024 4096; do

            CUDA_VISIBLE_DEVICES="$GPU" \
                "$D/bench" "$M" 4096 4096 \
                | tee "$D/result_${M}.log"

        done
    done
done
