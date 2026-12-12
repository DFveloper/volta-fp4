#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1

OUT=$(mktemp -d fold_ab_results.XXXXXX)

for shape in \
    "64 64 32 2" \
    "64 128 64 1"
do
    read -r BM BN BK U <<< "$shape"

    D="$OUT/m${BM}_n${BN}_k${BK}_u${U}"
    mkdir -p "$D"

    for MODE in old half2; do
        SRC=gemm_operand1.cu

        if [[ "$MODE" == half2 ]]; then
            SRC=gemm_operand1_half2.cu
        fi

        echo "===== BUILD $D $MODE ====="

        nvcc -O3 -std=c++17 -arch=sm_70 \
            -DBM="$BM" -DBN="$BN" -DBK="$BK" \
            -DWM=2 -DWN=2 \
            -DPIPE_BUFFERS=1 \
            -DK_UNROLL="$U" \
            -DGROUP_M=2 \
            -DMIN_BLOCKS=0 \
            -lineinfo -Xptxas=-v \
            "$SRC" -o "$D/$MODE" \
            2>&1 | tee "$D/${MODE}_build.log"

        cuobjdump --dump-resource-usage \
            "$D/$MODE" > "$D/${MODE}_resources.txt"

        cuobjdump --dump-sass \
            "$D/$MODE" > "$D/${MODE}.sass"

        "$D/$MODE" 24 96 80
        "$D/$MODE" 152 160 112
    done

    for M in 128 1024 4096; do
        for ROUND in 1 2 3; do

            if (( ROUND % 2 == 1 )); then
                MODES="old half2"
            else
                MODES="half2 old"
            fi

            for MODE in $MODES; do
                echo
                echo "===== $D M=$M $MODE R=$ROUND ====="

                "$D/$MODE" "$M" 4096 4096 \
                    | tee "$D/${MODE}_m${M}_r${ROUND}.log"
            done
        done
    done
done

echo "Results: $OUT"
