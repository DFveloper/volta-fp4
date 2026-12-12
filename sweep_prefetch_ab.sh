#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
unset VOLTA_BENCH_ONLY VOLTA_BENCH_F16 VOLTA_BENCH_GRAPH

ENGINE="$HOME/aikar-engine"
SRC="$ENGINE/ggml/src/ggml-cuda/volta-nvfp4.cu"
OUT=$(mktemp -d "$HOME/volta-fp4/prefetch_ab.XXXXXX")

cp "$SRC" "$OUT/old.cu"

ACTIVE="$OUT/old.cu"

cleanup() {
    if cmp -s "$SRC" "$ACTIVE"; then
        cp "$OUT/old.cu" "$SRC"
    else
        echo "External source change detected; not overwriting."
    fi
    echo "Original backup: $OUT/old.cu"
}

trap cleanup EXIT

python3 - "$OUT" <<'PY'
from pathlib import Path
import sys

d = Path(sys.argv[1])
src = (d / "old.cu").read_text()

early = """            if (has_next) {
                load<BM>(a, sa, pa, m0, k0 + BK, rows, k);
                load<BN, true>(b, sb, pb, n0, k0 + BK, n, k);
            }"""

late = """            if (has_next) {
                __syncthreads();
                commit<BM>(pa, as);"""

assert src.count(early) == 1
assert src.count(late) == 1

for mode, operand in [
    ("late_a", "load<BM>(a, sa, pa, m0, k0 + BK, rows, k);"),
    ("late_b", "load<BN, true>(b, sb, pb, n0, k0 + BK, n, k);"),
]:
    e = early.replace(
        operand,
        "if constexpr (BK < 64) {\n"
        "                    " + operand + "\n"
        "                }"
    )

    l = late.replace(
        "                __syncthreads();",
        "                if constexpr (BK >= 64) {\n"
        "                    " + operand + "\n"
        "                }\n"
        "                __syncthreads();",
        1
    )

    s = src.replace(early, e, 1).replace(late, l, 1)

    (d / f"{mode}.cu").write_text(s)

print("Variants generated")
PY

cd "$ENGINE"

for MODE in old late_a late_b old; do

    echo "===== $MODE ====="

    cmp -s "$SRC" "$ACTIVE" || {
        echo "Source changed externally"
        exit 1
    }

    cp "$OUT/$MODE.cu" "$SRC"
    ACTIVE="$OUT/$MODE.cu"

    D=$(mktemp -d "$OUT/$MODE.XXXXXX")

    cmake --build build \
        --target test-volta-nvfp4 \
        -j 4 2>&1 | tee "$D/build.log"

    build/bin/test-volta-nvfp4 \
        | tee "$D/correctness.log"

    python3 scripts/rank_volta_fp4.py \
        --engine-only \
        --engine-binary build/bin/test-volta-nvfp4 \
        --shape 1024x4096x4096 \
        --shape 4096x4096x4096 \
        --shape 1024x11008x4096 \
        --rounds 3 \
        | tee "$D/benchmark.log"

done

echo "Results: $OUT"
