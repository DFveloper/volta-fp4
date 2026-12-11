#!/usr/bin/env bash
set -euo pipefail

GPU="${CUDA_VISIBLE_DEVICES:-1}"
NVCC="${NVCC:-nvcc}"

for shape in \
    "64 64 32 1 4" \
    "64 64 32 2 4" \
    "64 128 64 1 2"
do
    read -r BM BN BK P U <<< "$shape"

    for S in 0 1; do
        for L in 0 1; do

            D="fast_results/m${BM}_n${BN}_k${BK}_p${P}_u${U}_s${S}_l${L}"

            mkdir -p "$D"

            echo
            echo "===== $D ====="

            "$NVCC" \
                -O3 -std=c++17 -arch=sm_70 \
                -DBM="$BM" \
                -DBN="$BN" \
                -DBK="$BK" \
                -DWM=2 -DWN=2 \
                -DPIPE_BUFFERS="$P" \
                -DK_UNROLL="$U" \
                -DFAST_SCALE="$S" \
                -DPAIR_LOAD="$L" \
                -Xptxas=-v \
                gemm_fast.cu -o "$D/bench" \
                > "$D/build.log" 2>&1

            cuobjdump --dump-sass \
                "$D/bench" > "$D/bench.sass"

            cuobjdump --dump-resource-usage \
                "$D/bench" > "$D/resources.txt"

            CUDA_VISIBLE_DEVICES="$GPU" \
                "$D/bench" 24 96 80

            for M in 128 1024 4096; do
                CUDA_VISIBLE_DEVICES="$GPU" \
                    "$D/bench" "$M" 4096 4096 \
                    | tee "$D/result_${M}.log"
            done
        done
    done
done
