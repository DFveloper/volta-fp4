#!/usr/bin/env bash
set -euo pipefail

GPU="${CUDA_VISIBLE_DEVICES:-1}"
NVCC="${NVCC:-nvcc}"

for shape in \
    "64 128 32 2 2" \
    "64 128 64 2 2" \
    "64 64 32 2 2" \
    "64 64 64 2 2" \
    "128 64 32 2 2" \
    "64 64 64 1 2"
do

    read -r BM BN BK WM WN <<< "$shape"

    for P in 0 1 2; do

        # P=0: synchronous baseline.
        if (( P == 0 )); then
            SRC="gemm_register.cu"
            BUFFERS=1
        else
            SRC="gemm_pipeline.cu"
            BUFFERS="$P"
        fi

        SMEM=$(( (BM+BN)*BK*2*BUFFERS ))

        if (( SMEM > 49152 )); then
            continue
        fi

        for U in 1 2 4; do

            D="pipeline_results/m${BM}_n${BN}_k${BK}_wm${WM}_wn${WN}_p${P}_u${U}"

            mkdir -p "$D"

            echo
            echo "===== $D ====="

            if ! "$NVCC" \
                -O3 -std=c++17 -arch=sm_70 \
                -DBM="$BM" -DBN="$BN" -DBK="$BK" \
                -DWM="$WM" -DWN="$WN" \
                -DPIPE_BUFFERS="$BUFFERS" \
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

            for M in 128 1024 4096; do

                CUDA_VISIBLE_DEVICES="$GPU" \
                    "$D/bench" "$M" 4096 4096 \
                    | tee "$D/result_${M}.log"

            done
        done
    done
done
