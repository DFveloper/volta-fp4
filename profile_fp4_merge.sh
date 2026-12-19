#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/volta-fp4"
export CUDA_VISIBLE_DEVICES=1

OUT=$(mktemp -d "$PWD/merge_profile.XXXXXX")

echo "Results: $OUT"

nvidia-smi > "$OUT/gpu.txt"
ncu --version > "$OUT/ncu_version.txt"
ncu --list-sections > "$OUT/sections.txt"

# Existing custom FP4.
nvcc -O3 -std=c++17 -arch=sm_70 \
    -lineinfo -Xptxas=-v \
    -DBM=64 -DBN=128 -DBK=64 \
    -DWM=2 -DWN=2 \
    -DPIPE_BUFFERS=1 \
    -DK_UNROLL=1 \
    -DGROUP_M=2 \
    -DMIN_BLOCKS=0 \
    gemm_operand1.cu \
    -o "$OUT/custom" \
    > "$OUT/custom.build.log" 2>&1

# Current CUTLASS FP4.
(
    cd fp8-backport

    nvcc -O3 -std=c++17 -arch=sm_70 \
        -lineinfo -Xptxas=-v \
        --expt-relaxed-constexpr \
        -I../cutlass/include \
        -I../cutlass/tools/util/include \
        -I"$HOME/volta-fp8" \
        -DBM=128 -DBN=128 -DBK=32 \
        -DWM=64 -DWN=64 \
        bench_cutlass_fp4_packed_brev.cu \
        -lcublas \
        -o "$OUT/cutlass" \
        > "$OUT/cutlass.build.log" 2>&1
)

for MODE in custom cutlass; do
    D="$OUT/$MODE.profile"
    mkdir -p "$D"

    BIN="$OUT/$MODE"

    if [[ "$MODE" == custom ]]; then
        FILTER='_Z9gemm_w4a4ILi2'
        ARGS=(4096 4096 4096)
    else
        FILTER='cutlass.*Kernel'
        ARGS=(4096 4096 4096 30)
    fi

    echo "===== $MODE: benchmark ====="

    "$BIN" "${ARGS[@]}" \
        > "$D/bench.log" 2>&1

    grep -E 'CTA|PASS|TFLOPS|resident=' \
        "$D/bench.log"

    cuobjdump --dump-resource-usage "$BIN" \
        > "$D/resources.txt"

    cuobjdump --dump-sass "$BIN" \
        > "$D/kernel.sass"

    echo "===== $MODE: NCU ====="

    ncu \
        --kernel-name-base mangled \
        --kernel-name "regex:$FILTER" \
        --launch-skip 5 \
        --launch-count 1 \
        --cache-control none \
        --clock-control base \
        --section SpeedOfLight \
        --section ComputeWorkloadAnalysis \
        --section MemoryWorkloadAnalysis \
        --section SchedulerStats \
        --section WarpStateStats \
        --section Occupancy \
        --section LaunchStats \
        --section SourceCounters \
        --import-source yes \
        --force-overwrite \
        -o "$D/report" \
        "$BIN" "${ARGS[@]}" \
        > "$D/ncu.log" 2>&1

    ncu --import "$D/report.ncu-rep" \
        --page details \
        > "$D/details.txt"

    ncu --import "$D/report.ncu-rep" \
        --page raw --csv \
        > "$D/raw.csv"

    ncu --import "$D/report.ncu-rep" \
        --page source --print-source sass \
        > "$D/source.txt"

    cat "$D/details.txt"
done

echo "Results: $OUT"
