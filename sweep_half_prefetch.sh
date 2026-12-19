#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
unset VOLTA_BENCH_ONLY VOLTA_BENCH_F16 VOLTA_BENCH_GRAPH

ENGINE="$HOME/aikar-engine-research.MiPBrS"
PREV="$HOME/volta-fp4/prefetch_ab.1WUZ6Z"

SRC="$ENGINE/ggml/src/ggml-cuda/volta-nvfp4.cu"
OUT=$(mktemp -d "$HOME/volta-fp4/launch_bounds.XXXXXX")

cmp "$SRC" "$PREV/old.cu"

cp "$PREV/old.cu" "$OUT/old.cu"
cp "$PREV/late_a.cu" "$OUT/late_a.cu"

ACTIVE="$OUT/old.cu"

cleanup() {
    if cmp -s "$SRC" "$ACTIVE"; then
        if ! cmp -s "$SRC" "$OUT/old.cu"; then
            cp "$OUT/old.cu" "$SRC"
        fi
    else
        echo "External source change detected"
    fi

    echo "Results: $OUT"
}

trap cleanup EXIT

python3 "$HOME/volta-fp4/gen_half_prefetch.py" "$OUT"

cd "$ENGINE"

for MODE in old half_a0 half_a1 late_a old; do

    echo
    echo "===== $MODE ====="

    cmp -s "$SRC" "$ACTIVE"
    cp "$OUT/$MODE.cu" "$SRC"
    ACTIVE="$OUT/$MODE.cu"

    D=$(mktemp -d "$OUT/$MODE.XXXXXX")

    if ! cmake --build build \
        --target test-volta-nvfp4 \
        -j 4 > "$D/build.log" 2>&1
    then
        tail -n 60 "$D/build.log"
        exit 1
    fi

    cuobjdump --dump-resource-usage \
        build/bin/libggml-cuda.so \
        > "$D/resources.txt"

    c++filt < "$D/resources.txt" \
        | grep -A1 -E 'Function.*gemm<128, 64, 64.*false>'

    if ! build/bin/test-volta-nvfp4 \
        > "$D/correctness.log" 2>&1
    then
        tail -n 60 "$D/correctness.log"
        exit 1
    fi

    tail -n 1 "$D/correctness.log"

    python3 scripts/rank_volta_fp4.py \
        --engine-only \
        --engine-binary build/bin/test-volta-nvfp4 \
        --shape 256x4096x4096 \
        --shape 512x4096x4096 \
        --shape 640x4096x4096 \
        --shape 768x4096x4096 \
        --shape 896x4096x4096 \
        --shape 1024x4096x4096 \
        --shape 512x11008x4096 \
        --shape 768x11008x4096 \
        --shape 1024x11008x4096 \
        --rounds 3 \
        | tee "$D/benchmark.log"

done
