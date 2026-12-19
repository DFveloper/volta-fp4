from pathlib import Path

s = Path("nvfp4_iterator_direct_branch.cuh").read_text()

def once(s, a, b):
    assert s.count(a) == 1, repr(a)
    return s.replace(a, b, 1)

s = once(
    s,
    """    CUTLASS_DEVICE
    void load(Fragment& frag) {

        if (!enabled_) {
            frag.clear();
            return;
        }""",
    """    CUTLASS_DEVICE
    void load(Fragment& frag) {

        static_assert(KTile == 32);
        static_assert(
            ThreadMap::Iterations::kContiguous == 1
        );

        if (!enabled_) {
            frag.clear();
            return;
        }

        // For K%128 == 0, every row starts
        // at an 8-byte-aligned address.
        // Odd NVFP4 blocks have aligned payloads.
        if (k_cursor_ & 64)
            load_body<true>(frag);
        else
            load_body<false>(frag);
    }

private:
    template<bool VEC64>
    CUTLASS_DEVICE
    void load_body(Fragment& frag) {"""
)

s = once(
    s,
    """                cutlass::arch::global_load<uint32_t,4>(
                    frag.lo[i], qs, true
                );

                cutlass::arch::global_load<uint32_t,4>(
                    frag.hi[i], qs+1, true
                );""",
    """                if constexpr (VEC64) {

                    uint2 words;

                    cutlass::arch::global_load<uint2,8>(
                        words, qs, true
                    );

                    frag.lo[i] = words.x;
                    frag.hi[i] = words.y;

                } else {

                    cutlass::arch::global_load<uint32_t,4>(
                        frag.lo[i], qs, true
                    );

                    cutlass::arch::global_load<uint32_t,4>(
                        frag.hi[i], qs+1, true
                    );
                }"""
)

Path("nvfp4_iterator_vec64.cuh").write_text(s)

h = Path("cutlass_fp4_direct_branch_sm70.cuh").read_text()

h = once(
    h,
    '"nvfp4_iterator_direct_branch.cuh"',
    '"nvfp4_iterator_vec64.cuh"'
)

Path("cutlass_fp4_vec64_sm70.cuh").write_text(h)

b = Path("bench_cutlass_fp4_direct_branch.cu").read_text()

b = once(
    b,
    '"cutlass_fp4_direct_branch_sm70.cuh"',
    '"cutlass_fp4_vec64_sm70.cuh"'
)

b = once(
    b,
    "    cudaDeviceProp prop;",
    """    if (K % 128) {
        fprintf(stderr,
            "VEC64 requires K divisible by 128\\n");
        return 1;
    }

    cudaDeviceProp prop;"""
)

Path("bench_cutlass_fp4_vec64.cu").write_text(b)

print("VEC64 variant generated")
