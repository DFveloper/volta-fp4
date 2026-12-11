#!/usr/bin/env bash
set -euo pipefail

GPU="${CUDA_VISIBLE_DEVICES:-1}"
NVCC="${NVCC:-nvcc}"

for shape in \
    "64 64 32 2 2 1" \
    "64 64 32 2 2 2" \
    "64 128 64 2 2 1" \
    "64 128 32 2 2 1" \
    "128 64 32 2 2 1"
do
    read -r BM BN BK WM WN P <<< "$shape"

    for V in 32 64 128; do

        if (( V == 32 )); then
            SRC="gemm_pipeline.cu"
        else
            SRC="gemm_vector${V}.cu"
        fi

        for U in 2 4; do

            D="vector_results/v${V}_m${BM}_n${BN}_k${BK}_wm${WM}_wn${WN}_p${P}_u${U}"
            mkdir -p "$D"

            echo
            echo "===== $D ====="

            if ! "$NVCC" \
                -O3 -std=c++17 -arch=sm_70 \
                -DBM="$BM" \
                -DBN="$BN" \
                -DBK="$BK" \
                -DWM="$WM" \
                -DWN="$WN" \
                -DPIPE_BUFFERS="$P" \
                -DK_UNROLL="$U" \
                -Xptxas=-v \
                "$SRC" -o "$D/bench" \
                > "$D/build.log" 2>&1
            then
                cat "$D/build.log"
                continue
            fi

            cuobjdump --dump-resource-usage \
                "$D/bench" > "$D/resources.txt"

            cuobjdump --dump-sass \
                "$D/bench" > "$D/bench.sass"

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
