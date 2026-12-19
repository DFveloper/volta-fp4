from pathlib import Path

src = Path("nvfp4_iterator.cuh").read_text()
header = Path("cutlass_fp4_sm70.cuh").read_text()
bench = Path("bench_cutlass_fp4.cu").read_text()

def once(s, a, b):
    assert s.count(a) == 1, repr(a)
    return s.replace(a, b, 1)

def addr32(s):
    s = once(
        s,
        """uintptr_t p =
                reinterpret_cast<uintptr_t>(iter_.get())
                - base_;""",
        """uint32_t p =
                uint32_t(reinterpret_cast<uintptr_t>(
                    iter_.get()))
                - uint32_t(base_);"""
    )

    s = once(
        s,
        "uintptr_t block = p >> 5;",
        "uint32_t block = p >> 5;"
    )

    s = once(
        s,
        "base_ + block * 36u;",
        "base_ + uintptr_t(block) * 36u;"
    )

    return s

def pair(s):
    s = "#include <cassert>\n" + s

    s = once(
        s,
        "static_assert(ThreadMap::kElementsPerAccess == 8);",
        """static_assert(ThreadMap::kElementsPerAccess == 8);
    static_assert(ThreadMap::Delta::kContiguous % 16 == 0);"""
    )

    s = once(
        s,
        """            cutlass::arch::global_load<uint32_t,4>(
                frag.lo[i], qs, valid
            );

            cutlass::arch::global_load<uint32_t,4>(
                frag.hi[i], qs + 1, valid
            );""",
        """            #ifdef FP4_VERIFY_PAIR

            unsigned peer_p = __shfl_xor_sync(
                0xffffffffu, uint32_t(p), 1);

            int peer_valid = __shfl_xor_sync(
                0xffffffffu, int(valid), 1);

            if (valid || peer_valid) {
                assert(valid && peer_valid);
                assert(peer_p == (uint32_t(p) ^ 4u));
            }

            #endif

            unsigned side = shift >> 2;
            uint32_t word = 0;

            cutlass::arch::global_load<uint32_t,4>(
                word, qs + side, valid
            );

            uint32_t peer = __shfl_xor_sync(
                0xffffffffu, word, 1
            );

            frag.lo[i] = side ? peer : word;
            frag.hi[i] = side ? word : peer;"""
    )

    return s

for mode, source in {
    "addr32": addr32(src),
    "pair": pair(src),
    "pair32": pair(addr32(src))
}.items():

    Path(f"nvfp4_iterator_{mode}.cuh").write_text(
        source
    )

    h = once(
        header,
        '"nvfp4_iterator.cuh"',
        f'"nvfp4_iterator_{mode}.cuh"'
    )

    Path(f"cutlass_fp4_{mode}_sm70.cuh").write_text(h)

    b = once(
        bench,
        '"cutlass_fp4_sm70.cuh"',
        f'"cutlass_fp4_{mode}_sm70.cuh"'
    )

    if "32" in mode:
        b = once(
            b,
            "    cudaDeviceProp prop;",
            """    // Logical packed offset must fit uint32_t.
    if (size_t(std::max(M,N))*K/2 >= (1ull<<32))
        return 1;

    cudaDeviceProp prop;"""
        )

    Path(f"bench_cutlass_fp4_{mode}.cu").write_text(b)

    print("Generated:", mode)
