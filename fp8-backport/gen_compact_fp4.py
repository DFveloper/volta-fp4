from pathlib import Path

s = Path("nvfp4_iterator.cuh").read_text()

def once(s, a, b):
    assert s.count(a) == 1, repr(a)
    return s.replace(a, b, 1)

s = once(
    s,
    "    uint32_t ctrl[Groups];\n",
    ""
)

s = once(
    s,
    "            ctrl[i] = 0;\n",
    ""
)

s = once(
    s,
    """            frag.ctrl[i] =
                uint32_t(scale) | (shift << 8);""",
    """            // Select the required eight nibbles.
            uint32_t lo =
                (frag.lo[i] >> shift)
                & 0x0f0f0f0fu;

            uint32_t hi =
                (frag.hi[i] >> shift)
                & 0x0f0f0f0fu;

            // Pack the scale into unused high nibbles.
            lo |= (uint32_t(scale) & 0x0fu) << 4;
            lo |= (uint32_t(scale) & 0xf0u) << 8;

            frag.lo[i] = lo;
            frag.hi[i] = hi;"""
)

s = once(
    s,
    """            unsigned shift = src.ctrl[g] >> 8;

            uint32_t lo = src.lo[g] >> shift;
            uint32_t hi = src.hi[g] >> shift;""",
    """            uint32_t lo = src.lo[g];
            uint32_t hi = src.hi[g];

            uint32_t scale =
                  ((lo >> 4) & 0x0fu)
                | ((lo >> 8) & 0xf0u);"""
)

s = once(
    s,
    "uint32_t s = fold_scale(src.ctrl[g]);",
    "uint32_t s = fold_scale(scale);"
)

s = once(
    s,
    """            uint8_t scale = 0;""",
    """            uint8_t scale = 0;

            frag.lo[i] = 0;
            frag.hi[i] = 0;"""
)

Path("nvfp4_iterator_compact.cuh").write_text(s)

s = Path("cutlass_fp4_sm70.cuh").read_text()

s = once(
    s,
    '"nvfp4_iterator.cuh"',
    '"nvfp4_iterator_compact.cuh"'
)

Path("cutlass_fp4_compact_sm70.cuh").write_text(s)

s = Path("bench_cutlass_fp4.cu").read_text()

s = once(
    s,
    '"cutlass_fp4_sm70.cuh"',
    '"cutlass_fp4_compact_sm70.cuh"'
)

Path("bench_cutlass_fp4_compact.cu").write_text(s)

print("Compact FP4 generated")
