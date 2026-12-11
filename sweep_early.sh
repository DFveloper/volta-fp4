#!/usr/bin/env bash
set -euo pipefail

GPU="${CUDA_VISIBLE_DEVICES:-1}"

for BK in 32 64; do

    for P in 1 2; do

        if (( P == 1 )); then
            MODES="0"
        else
            MODES="0 1 2 3"
        fi

        for E in $MODES; do

            D="early_results/k${BK}_p${P}_e${E}"
            mkdir -p "$D"

            echo
            echo "===== $D ====="

            if ! nvcc \
                -O3 -std=c++17 -arch=sm_70 \
                -DBM=64 -DBN=64 -DBK="$BK" \
                -DWM=2 -DWN=2 \
                -DPIPE_BUFFERS="$P" \
                -DK_UNROLL=4 \
                -DGROUP_M=8 \
                -DMIN_BLOCKS=0 \
                -DEARLY_COMMIT="$E" \
                -lineinfo -Xptxas=-v \
                gemm_early.cu -o "$D/bench" \
                2>&1 | tee "$D/build.log"
            then
                continue
            fi

            cuobjdump --dump-resource-usage \
                "$D/bench" > "$D/resources.txt"

            CUDA_VISIBLE_DEVICES="$GPU" \
                "$D/bench" 152 160 80

            for C in -1 100; do

                R="${D}_c${C}"
                mkdir -p "$R"

                cp "$D/resources.txt" "$R/resources.txt"

                for M in 1024 4096; do

                    CUDA_VISIBLE_DEVICES="$GPU" \
                        SMEM_CARVEOUT="$C" \
                        "$D/bench" "$M" 4096 4096 \
                        | tee "$R/result_${M}.log"
                done
            done
        done
    done
done
