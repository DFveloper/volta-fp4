#!/usr/bin/env bash
set -euo pipefail

GPU="${CUDA_VISIBLE_DEVICES:-1}"
NVCC="${NVCC:-nvcc}"

for shape in \
    "64 64 32 4 128" \
    "64 128 64 2 256"
do
    read -r BM BN BK U T <<< "$shape"

    if (( T == 128 )); then
        BOUNDS="0 5 6 7 8"
    else
        BOUNDS="0 3 4"
    fi

    for G in 1 2 4 8; do
        for LB in $BOUNDS; do

            D="raster_fast_results/m${BM}_n${BN}_k${BK}_u${U}_g${G}_lb${LB}"
            mkdir -p "$D"

            echo
            echo "===== $D ====="

            if ! "$NVCC" \
                -O3 -std=c++17 -arch=sm_70 \
                -DBM="$BM" \
                -DBN="$BN" \
                -DBK="$BK" \
                -DWM=2 -DWN=2 \
                -DPIPE_BUFFERS=1 \
                -DK_UNROLL="$U" \
                -DGROUP_M="$G" \
                -DMIN_BLOCKS="$LB" \
                -Xptxas=-v \
                gemm_raster_fast.cu \
                -o "$D/bench" \
                2>&1 | tee "$D/build.log"
            then
                echo "Compilation failed: $D"
                continue
            fi

            cuobjdump --dump-resource-usage \
                "$D/bench" > "$D/resources.txt"

            # Correctness: partial M/N/K tiles
            CUDA_VISIBLE_DEVICES="$GPU" \
                "$D/bench" 24 96 80

            # Correctness: incomplete raster group
            CUDA_VISIBLE_DEVICES="$GPU" \
                "$D/bench" 152 160 80

            for M in 128 1024 4096; do

                MT=$(( (M+BM-1)/BM ))

                # Avoid mostly empty CTA groups.
                if (( G > MT )); then
                    continue
                fi

                CUDA_VISIBLE_DEVICES="$GPU" \
                    "$D/bench" "$M" 4096 4096 \
                    | tee "$D/result_${M}.log"

            done
        done
    done
done
