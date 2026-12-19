from pathlib import Path

src = Path(
    "nvfp4_iterator_direct_branch.cuh"
).read_text()

header = Path(
    "cutlass_fp4_direct_branch_sm70.cuh"
).read_text()

bench = Path(
    "bench_cutlass_fp4_direct_branch.cu"
).read_text()

def once(s, a, b):
    assert s.count(a) == 1, repr(a)
    return s.replace(a, b, 1)

fragment = r"""
template<int N>
struct RawFragment {
    static_assert(N % 8 == 0);

    static constexpr int kElements = N;
    static constexpr int Groups = N/8;

    uint32_t words[Groups];
    uint32_t scales[Groups];

    CUTLASS_DEVICE
    void clear() {
        #pragma unroll
        for (int i=0; i<Groups; ++i) {
            words[i] = 0;
            scales[i] = 0;
        }
    }
};

"""

a = src.index("template<int N>\nstruct RawFragment")
b = src.index("template<\n    typename Shape_", a)

base = src[:a] + fragment + src[b:]

a = base.index("uint8_t scale = 0;", b - 200
               if b >= 200 else 0)

b = base.index(
    "uint32_t(scale) | (shift<<8);", a
) + len("uint32_t(scale) | (shift<<8);")

base = base[:a] + r"""
uint8_t scale = 0;

                cutlass::arch::global_load<uint32_t,4>(
                    frag.words[i],
                    qs + (shift >> 2),
                    true
                );

                cutlass::arch::global_load<uint8_t,1>(
                    scale, raw+sub, true
                );

                frag.scales[i] = scale;""" + base[b:]

transform = r"""
template<int N>
struct FoldFragment {
    using Input = RawFragment<N>;
    using Output = cutlass::Array<cutlass::half_t,N>;

    CUTLASS_DEVICE
    Output operator()(Input const& src) const {
        Output dst;

        #pragma unroll
        for (int g=0; g<N/8; ++g) {

            uint32_t x = src.words[g];
            uint32_t s = fold_scale(src.scales[g]);

            @DECODE@

            #pragma unroll
            for (int j=0; j<4; ++j) {

                uint32_t h = mul2(r[j],s);

                dst[g*8+j*2] =
                    cutlass::half_t::bitcast(
                        uint16_t(h)
                    );

                dst[g*8+j*2+1] =
                    cutlass::half_t::bitcast(
                        uint16_t(h>>16)
                    );
            }
        }

        return dst;
    }
};

} // namespace volta_fp4
"""

decoders = {
    "packed_nibble": r"""
            uint32_t lo = x;
            uint32_t hi = x >> 4;

            uint32_t a =
                ((lo & 0x08080808u)<<4) |
                ((lo & 0x07070707u)<<1);

            uint32_t b =
                ((hi & 0x08080808u)<<4) |
                ((hi & 0x07070707u)<<1);

            uint32_t r[4] = {
                __byte_perm(a,0u,0x1404),
                __byte_perm(a,0u,0x3424),
                __byte_perm(b,0u,0x1404),
                __byte_perm(b,0u,0x3424)
            };
""",
    "packed_brev": r"""
            constexpr uint32_t mask =
                0x8e008e00u;

            uint32_t rev = __brev(x);

            uint32_t r[4] = {
                x & mask,
                __byte_perm(x,0u,0x2404) & mask,
                rev & mask,
                __byte_perm(rev,0u,0x2404) & mask
            };
"""
}

encoders = {
    "packed_nibble": r"""
__device__ uint32_t encode4(unsigned q, int j) {
    return (q & 15u)
        << ((j&3)*8 + (j>>2)*4);
}
""",
    "packed_brev": r"""
__device__ uint32_t encode4(unsigned q, int j) {
    uint32_t enc =
        ((q&8u)<<4) | ((q&7u)<<1);

    if (j&4)
        enc = __brev(enc)>>24;

    unsigned byte =
        (0x13022031u>>(4*j))&3u;

    return enc<<(byte*8);
}
"""
}

for mode, decoder in decoders.items():

    a = base.index("template<int N>\nstruct FoldFragment")

    body = base[:a] + transform.replace(
        "@DECODE@", decoder
    )

    Path(
        f"nvfp4_iterator_{mode}.cuh"
    ).write_text(body)

    h = once(
        header,
        '"nvfp4_iterator_direct_branch.cuh"',
        f'"nvfp4_iterator_{mode}.cuh"'
    )

    Path(
        f"cutlass_fp4_{mode}_sm70.cuh"
    ).write_text(h)

    b = once(
        bench,
        '"cutlass_fp4_direct_branch_sm70.cuh"',
        f'"cutlass_fp4_{mode}_sm70.cuh"'
    )

    b = once(
        b,
        "__global__ void init_nvfp4(",
        encoders[mode]
        + "\n__global__ void init_nvfp4("
    )

    b = once(
        b,
        "for(int j=0; j<8; ++j) {",
        """uint32_t w0=0, w1=0;

        for(int j=0; j<8; ++j) {"""
    )

    b = once(
        b,
        """p[4+sub*8+j] =
                uint8_t(a | (b<<4));""",
        """w0 |= encode4(a,j);
            w1 |= encode4(b,j);"""
    )

    b = once(
        b,
        """ref[i*64+sub*16+j+8] =
                __float2half_rn(e2m1_ref(b)*scale);
        }""",
        """ref[i*64+sub*16+j+8] =
                __float2half_rn(e2m1_ref(b)*scale);
        }

        auto words = reinterpret_cast<uint32_t*>(
            p+4+sub*8
        );

        words[0] = w0;
        words[1] = w1;"""
    )

    Path(
        f"bench_cutlass_fp4_{mode}.cu"
    ).write_text(b)

    print("Generated:", mode)
