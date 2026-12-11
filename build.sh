#!/usr/bin/env bash
set -euo pipefail

NVCC="${NVCC:-nvcc}"

"$NVCC" \
    -std=c++17 \
    -O3 \
    -arch=sm_70 \
    -lineinfo \
    -Xptxas=-v \
    bench.cu \
    -o bench 2>&1 | tee build.log

cuobjdump --dump-sass bench > bench.sass
cuobjdump --dump-resource-usage bench > resources.txt

echo
echo "Build complete."
