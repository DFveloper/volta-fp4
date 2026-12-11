#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

for MODE in 0 1; do

    for SHAPE in \
        "4096 4096" \
        "11008 4096" \
        "4096 11008" \
        "65536 4096"
    do

        read -r N K <<< "$SHAPE"

        for M in 1 8 128; do

            if (( M <= 8 )); then
                BIN=./cold_m8_n32

                if (( M == 1 )); then
                    SPLITS="1 8 16 32"
                else
                    SPLITS="1 4 8 12"
                fi
            else
                BIN=./cold_m64_n64
                SPLITS="1 2 4"
            fi

            for S in $SPLITS; do

                D="cold_results/c${MODE}"
                mkdir -p "$D"

                echo
                echo "COLD=$MODE M=$M N=$N K=$K S=$S"

                COLD_CACHE="$MODE" \
                    "$BIN" "$M" "$N" "$K" "$S" \
                    | tee "$D/m${M}_n${N}_k${K}_s${S}.log"

            done
        done
    done
done
