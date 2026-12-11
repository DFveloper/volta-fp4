#!/usr/bin/env bash
set -euo pipefail

NVCC="${NVCC:-nvcc}"
GPU="${CUDA_VISIBLE_DEVICES:-1}"
RUNS="${RUNS:-1}"

run() {
    local R="$1"
    local C="$2"
    local T="$3"
    local U="$4"

    local D="results/r${R}_c${C}_t${T}_u${U}"

    mkdir -p "$D"

    echo
    echo "=========================================="
    echo " REUSE=$R CHAINS=$C THREADS=$T UNROLL=$U"
    echo "=========================================="

    if ! "$NVCC" \
        -std=c++17 \
        -O3 \
        -arch=sm_70 \
        -DMMA_REUSE="$R" \
        -DACC_CHAINS="$C" \
        -DBENCH_THREADS="$T" \
        -DOUTER_UNROLL="$U" \
        -Xptxas=-v \
        -lineinfo \
        bench_ilp.cu \
        -o "$D/bench" \
        > "$D/build.log" 2>&1
    then
        cat "$D/build.log"
        return 1
    fi

    cuobjdump --dump-resource-usage \
        "$D/bench" > "$D/resources.txt"

    for ((i=1; i<=RUNS; i++)); do
        CUDA_VISIBLE_DEVICES="$GPU" \
            "$D/bench" | tee "$D/result-$i.log"
    done

    echo
    echo "--- Fused kernel register usage ---"

    grep -A1 'Function .*fused_kernel' \
        "$D/resources.txt" || true
}

case "${1:-chains}" in

    chains)
        for R in 8 16 32; do
            for C in 2 4 8; do
                run "$R" "$C" 128 4
            done
        done
        ;;

    layout)
        R="${2:-16}"
        C="${3:-4}"

        for T in 64 128 256; do
            for U in 1 2 4 8; do
                run "$R" "$C" "$T" "$U"
            done
        done
        ;;

    one)
        run "$2" "$3" "$4" "$5"
        ;;

    *)
        echo "Usage:"
        echo "  $0 chains"
        echo "  $0 layout REUSE CHAINS"
        echo "  $0 one REUSE CHAINS THREADS UNROLL"
        exit 1
        ;;
esac
