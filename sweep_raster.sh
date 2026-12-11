#!/usr/bin/env bash
set -euo pipefail

GPU="${CUDA_VISIBLE_DEVICES:-1}"
NVCC="${NVCC:-nvcc}"

run() {
    local BM=$1 BN=$2 BK=$3
    local WM=$4 WN=$5 P=$6 U=$7
    local G=$8 LB=$9

    local D="raster_results/m${BM}_n${BN}_k${BK}_wm${WM}_wn${WN}_p${P}_u${U}_g${G}_lb${LB}"

    mkdir -p "$D"

    echo
    echo "===== $D ====="

    "$NVCC" \
        -O3 -std=c++17 -arch=sm_70 \
        -DBM="$BM" -DBN="$BN" -DBK="$BK" \
        -DWM="$WM" -DWN="$WN" \
        -DPIPE_BUFFERS="$P" \
        -DK_UNROLL="$U" \
        -DGROUP_M="$G" \
        -DMIN_BLOCKS="$LB" \
        -Xptxas=-v \
        gemm_raster.cu -o "$D/bench" \
        2>&1 | tee "$D/build.log"

    cuobjdump --dump-resource-usage \
        "$D/bench" > "$D/resources.txt"

    CUDA_VISIBLE_DEVICES="$GPU" \
        "$D/bench" 24 96 80

    for M in 128 1024 4096; do
        CUDA_VISIBLE_DEVICES="$GPU" \
            "$D/bench" "$M" 4096 4096 \
            | tee "$D/result_${M}.log"
    done
}

case "${1:-raster}" in

    raster)
        for G in 1 2 4 8 16 32; do
            run 64 64 32 2 2 1 4 "$G" 0
            run 64 128 64 2 2 1 2 "$G" 0
        done
        ;;

    bounds)
        G="${2:-4}"

        for LB in 0 2 3 4; do
            run 64 64 32 2 2 1 4 "$G" "$LB"
            run 64 128 64 2 2 1 2 "$G" "$LB"
        done
        ;;

    large)
        G="${2:-4}"

        for shape in \
            "128 128 32 4 2" \
            "128 128 32 2 4" \
            "64 128 32 4 2" \
            "128 64 32 4 2" \
            "128 128 64 4 2" \
            "128 128 64 2 4" \
            "64 128 32 2 4"
        do
            read -r BM BN BK WM WN <<< "$shape"

            for U in 2 4; do
                run "$BM" "$BN" "$BK" \
                    "$WM" "$WN" 1 "$U" "$G" 0
            done
        done
        ;;

esac
