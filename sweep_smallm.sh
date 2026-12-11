#!/usr/bin/env bash
set -euo pipefail

GPU="${CUDA_VISIBLE_DEVICES:-1}"

for shape in \
    "8 32 16 1 1" \
    "8 64 32 1 2" \
    "8 128 32 1 4" \
    "16 32 32 1 1" \
    "16 64 32 1 2" \
    "16 64 32 2 2" \
    "16 128 32 2 2" \
    "32 32 32 2 1" \
    "32 64 32 2 2" \
    "32 128 32 2 2" \
    "64 64 32 2 2"
do
    read -r BM BN BK WM WN <<< "$shape"

    for U in 2 4; do

        D="smallm_results/m${BM}_n${BN}_k${BK}_wm${WM}_wn${WN}_u${U}"
        mkdir -p "$D"

        echo "===== $D ====="

        if ! nvcc \
            -O3 -std=c++17 -arch=sm_70 \
            -DBM="$BM" -DBN="$BN" -DBK="$BK" \
            -DWM="$WM" -DWN="$WN" \
            -DPIPE_BUFFERS=1 \
            -DK_UNROLL="$U" \
            -DGROUP_M=1 \
            -DMIN_BLOCKS=0 \
            -Xptxas=-v \
            compare_small.cu \
            -lcublas -o "$D/bench" \
            2>&1 | tee "$D/build.log"
        then
            continue
        fi

        cuobjdump --dump-resource-usage \
            "$D/bench" > "$D/resources.txt"

        CUDA_VISIBLE_DEVICES="$GPU" \
            "$D/bench" 24 96 80

        for M in 8 16 32 64 128; do

            CUDA_VISIBLE_DEVICES="$GPU" \
                "$D/bench" "$M" 4096 4096 \
                | tee "$D/result_${M}.log"

        done
    done
done
