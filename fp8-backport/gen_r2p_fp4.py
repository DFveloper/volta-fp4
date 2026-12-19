from pathlib import Path

src = Path("nvfp4_iterator_kmajor.cuh").read_text()

def once(s, a, b):
    assert s.count(a) == 1, repr(a)
    return s.replace(a, b, 1)

# Generate the same AND + SETP pattern as FP8.
ptx = [
    "{",
    ".reg .pred p<4>;",
    ".reg .b32 t<4>;",
    ".reg .b32 w<4>;",
    ".reg .b32 s<4>;",
]

for i in range(4):
    ptx += [
        f"mov.b32 w{i}, 0;",
        f"mov.b32 s{i}, 0;",
    ]

for i in range(4):
    ptx.append(
        f"and.b32 t{i}, %16, {1 << i};"
    )

for i in range(4):
    ptx.append(
        f"setp.ne.b32 p{i}, t{i}, 0;"
    )

for i in range(4):
    ptx += [
        f"@p{i} ld.global.u32 w{i}, [%{8+i}];",
        f"@p{i} ld.global.u8 s{i}, [%{12+i}];",
    ]

for i in range(4):
    ptx += [
        f"mov.b32 %{i}, w{i};",
        f"mov.b32 %{4+i}, s{i};",
    ]

ptx.append("}")

asm_body = "\n".join(
    '            "' + line + '\\n"'
    for line in ptx
)

impl = r"""
    CUTLASS_DEVICE
    void load(Fragment& frag) {

        static_assert(Fragment::Groups == 4);
        static_assert(
            ThreadMap::Iterations::kContiguous == 1
        );
        static_assert(
            ThreadMap::Iterations::kStrided == 4
        );

        if (!enabled_) {
            frag.clear();
            return;
        }

#if FP4_R2P_MODE == 0

        #pragma unroll
        for (int i=0; i<4; ++i) {

            bool valid =
                (row_mask_ & (1u<<i)) != 0;

            uint8_t scale = 0;
            frag.words[i] = 0;

            cutlass::arch::global_load<uint32_t,4>(
                frag.words[i],
                data_ + i*data_step_,
                valid
            );

            cutlass::arch::global_load<uint8_t,1>(
                scale,
                scale_ + i*scale_step_,
                valid
            );

            frag.scales[i] = scale;
        }

#else

        asm volatile(
@PTX@

            : "=r"(frag.words[0]),
              "=r"(frag.words[1]),
              "=r"(frag.words[2]),
              "=r"(frag.words[3]),
              "=r"(frag.scales[0]),
              "=r"(frag.scales[1]),
              "=r"(frag.scales[2]),
              "=r"(frag.scales[3])

            : "l"(data_),
              "l"(data_ + data_step_),
              "l"(data_ + 2*data_step_),
              "l"(data_ + 3*data_step_),

              "l"(scale_),
              "l"(scale_ + scale_step_),
              "l"(scale_ + 2*scale_step_),
              "l"(scale_ + 3*scale_step_),

              "r"(row_mask_)

            : "memory"
        );

#endif
    }
"""

src = """
#ifndef FP4_R2P_MODE
#define FP4_R2P_MODE 0
#endif
""" + src

src = once(
    src,
    "    bool enabled_;",
    """    bool enabled_;
    unsigned row_mask_;"""
)

# Four independent row predicates.
anchor = "        enabled_ = true;"

assert anchor in src

src = src.replace(
    anchor,
    """        row_mask_ = 0;

        #pragma unroll
        for (int i=0; i<4; ++i) {

            int r =
                row + i*ThreadMap::Delta::kStrided;

            row_mask_ |=
                unsigned(r < rows) << i;
        }

        enabled_ = true;""",
    1
)

a = src.index(
    "    CUTLASS_DEVICE\n    void load(Fragment& frag)"
)

b = src.index("\n};", a)

src = (
    src[:a]
    + impl.replace("@PTX@", asm_body)
    + src[b:]
)

Path("nvfp4_iterator_r2p.cuh").write_text(src)

h = Path("cutlass_fp4_kmajor_sm70.cuh").read_text()

h = once(
    h,
    '"nvfp4_iterator_kmajor.cuh"',
    '"nvfp4_iterator_r2p.cuh"'
)

Path("cutlass_fp4_r2p_sm70.cuh").write_text(h)

s = Path("bench_cutlass_fp4_kmajor.cu").read_text()

s = once(
    s,
    '"cutlass_fp4_kmajor_sm70.cuh"',
    '"cutlass_fp4_r2p_sm70.cuh"'
)

# K-major layout permits partial M/N tiles.
# Retain existing K and N-alignment requirements.
s = once(
    s,
    "if (M%BM || N%BN || K%64 || K%BK ||",
    "if (K%64 || K%BK ||"
)

Path("bench_cutlass_fp4_r2p.cu").write_text(s)

print("FP4 R2P variants generated")
