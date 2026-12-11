#!/usr/bin/env bash
set -euo pipefail

GPU="${CUDA_VISIBLE_DEVICES:-1}"
NVCC="${NVCC:-nvcc}"

for shape in \
    "64 64 32 2 4" \
    "64 64 32 1 4" \
    "64 128 64 1 2" \
    "64 128 64 1 4"
do
    read -r BM BN BK P U <<< "$shape"

    for V in 32 64 128 164 228; do

        case "$V" in
            32)  SRC=gemm_pipeline.cu ;;
            64)  SRC=gemm_vector64.cu ;;
            128) SRC=gemm_vector128.cu ;;
            164) SRC=gemm_swizzle64.cu ;;
            228) SRC=gemm_swizzle128.cu ;;
        esac

        D="swizzle_results/v${V}_m${BM}_n${BN}_k${BK}_p${P}_u${U}"
        mkdir -p "$D"

        echo
        echo "===== $D ====="

        "$NVCC" \
            -O3 -std=c++17 -arch=sm_70 \
            -DBM="$BM" -DBN="$BN" -DBK="$BK" \
            -DWM=2 -DWN=2 \
            -DPIPE_BUFFERS="$P" \
            -DK_UNROLL="$U" \
            -Xptxas=-v \
            "$SRC" -o "$D/bench" \
            > "$D/build.log" 2>&1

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
