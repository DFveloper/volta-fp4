#!/usr/bin/env bash
set -euo pipefail

GPU="${CUDA_VISIBLE_DEVICES:-1}"

for shape in \
    "64 64 32 2" \
    "64 64 48 1" \
    "64 64 48 3" \
    "64 64 64 2" \
    "64 128 32 2" \
    "64 128 64 1"
do
    read -r BM BN BK U <<< "$shape"

    for P in base 0 1 2 3; do

        if [[ "$P" == base ]]; then
            SRC=gemm_epilogue.cu
            KU=$((U*2))
        else
            SRC="gemm_operand${P}.cu"
            KU=$U
        fi

        D="operand_results/m${BM}_n${BN}_k${BK}_u${KU}_op${P}"
        mkdir -p "$D"

        echo
        echo "===== $D ====="

        if ! nvcc \
            -O3 -std=c++17 -arch=sm_70 \
            -DBM="$BM" -DBN="$BN" -DBK="$BK" \
            -DWM=2 -DWN=2 \
            -DPIPE_BUFFERS=1 \
            -DK_UNROLL="$KU" \
            -DGROUP_M=2 \
            -DMIN_BLOCKS=0 \
            -lineinfo -Xptxas=-v \
            "$SRC" -o "$D/bench" \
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
            "$D/bench" 152 160 112

        for M in 128 1024 4096; do

            CUDA_VISIBLE_DEVICES="$GPU" \
                "$D/bench" "$M" 4096 4096 \
                | tee "$D/result_${M}.log"

        done
    done
done
