#!/usr/bin/env bash
set -euo pipefail

GPU="${CUDA_VISIBLE_DEVICES:-1}"
NVCC="${NVCC:-nvcc}"

for shape in \
    "64 32 128" \
    "32 64 128" \
    "32 128 64" \
    "64 64 64" \
    "64 128 64" \
    "128 64 32"
do
    read -r BM BN BK <<< "$shape"

    for warp in \
        "1 1" \
        "2 1" \
        "1 2" \
        "2 2" \
        "4 1" \
        "1 4"
    do
        read -r WM WN <<< "$warp"

        if (( BM % (8*WM) != 0 )); then
            continue
        fi

        if (( BN % (32*WN) != 0 )); then
            continue
        fi

        T=$(( BM * BN / (8*WM*WN) ))

        if (( T < 64 || T > 512 )); then
            continue
        fi

        if (( (BM+BN)*BK*2 > 49152 )); then
            continue
        fi

        D="register_results/m${BM}_n${BN}_k${BK}_wm${WM}_wn${WN}"
        mkdir -p "$D"

        echo
        echo "===== CTA $BM $BN $BK | WARP $WM $WN ====="

        if ! "$NVCC" \
            -O3 -std=c++17 -arch=sm_70 \
            -DBM="$BM" \
            -DBN="$BN" \
            -DBK="$BK" \
            -DWM="$WM" \
            -DWN="$WN" \
            -DK_UNROLL=2 \
            -Xptxas=-v \
            gemm_register.cu \
            -o "$D/bench" \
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
