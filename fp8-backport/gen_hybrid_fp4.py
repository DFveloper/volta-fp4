from pathlib import Path

src = Path("nvfp4_iterator_plane_brev.cuh").read_text()
header = Path("cutlass_fp4_plane_brev_sm70.cuh").read_text()
bench = Path("bench_cutlass_fp4_plane_brev.cu").read_text()

def once(s, a, b):
    assert s.count(a) == 1, repr(a)
    return s.replace(a, b, 1)

for mode in ("kmajor", "warp8"):

    s = once(
        src,
        "uint32_t scale_step_;",
        """uint32_t scale_step_;
    uint32_t data_kstep_;
    uint32_t scale_kstep_;"""
    )

    a = s.index("        data_ = base")
    b = s.index("        enabled_ = true;", a)

    if mode == "kmajor":
        # [K/8][rows], [K/16][rows]
        layout = r"""
        data_ = base
            + (uint64_t(k/8)*rows + row)*4;

        scale_ = base
            + uint64_t(rows)*(K/2)
            + uint64_t(k/16)*rows + row;

        data_step_ =
            4*ThreadMap::Delta::kStrided;

        scale_step_ =
            ThreadMap::Delta::kStrided;

        data_kstep_ = rows*4;
        scale_kstep_ = rows;

"""
    else:
        # [rows/8][K/8][8]
        # [rows/8][K/16][8]
        layout = r"""
        static_assert(
            ThreadMap::Delta::kStrided % 8 == 0
        );

        data_ = base
            + uint64_t(row/8)*(K/2)*8
            + (k/8)*32
            + (row%8)*4;

        scale_ = base
            + uint64_t(rows)*(K/2)
            + uint64_t(row/8)*(K/16)*8
            + (k/16)*8
            + row%8;

        data_step_ =
            (K/2)*ThreadMap::Delta::kStrided;

        scale_step_ =
            (K/16)*ThreadMap::Delta::kStrided;

        data_kstep_ = 32;
        scale_kstep_ = 8;

"""

    s = s[:a] + layout + s[b:]

    s = once(
        s,
        "data_ += KTile/2;",
        "data_ += (KTile/8)*data_kstep_;"
    )

    s = once(
        s,
        "scale_ += KTile/16;",
        "scale_ += (KTile/16)*scale_kstep_;"
    )

    s = once(
        s,
        "d+c*(DC/2)",
        "d+c*(DC/8)*data_kstep_"
    )

    s = once(
        s,
        "sc+c*(DC/16)",
        "sc+c*(DC/16)*scale_kstep_"
    )

    Path(f"nvfp4_iterator_{mode}.cuh").write_text(s)

    h = once(
        header,
        '"nvfp4_iterator_plane_brev.cuh"',
        f'"nvfp4_iterator_{mode}.cuh"'
    )

    Path(f"cutlass_fp4_{mode}_sm70.cuh").write_text(h)

    s = once(
        bench,
        '"cutlass_fp4_plane_brev_sm70.cuh"',
        f'"cutlass_fp4_{mode}_sm70.cuh"'
    )

    s = once(
        s,
        """size_t blocks,
    unsigned seed""",
        """size_t blocks,
    int rows, int K,
    unsigned seed"""
    )

    s = once(s, "A8,A,na/64,123", "A8,A,na/64,M,K,123")
    s = once(s, "B8,B,nb/64,456", "B8,B,nb/64,N,K,456")

    a = s.index("    uint8_t* base =", s.index(
        "__global__ void init_nvfp4("
    ))

    b = s.index("    for(int sub=0;", a)

    s = s[:a] + r"""
    uint8_t* base =
        reinterpret_cast<uint8_t*>(dst);

    uint32_t* data =
        reinterpret_cast<uint32_t*>(base);

    uint8_t* scales =
        base + size_t(rows)*K/2;

    const size_t row = i/(K/64);
    const size_t kb = i%(K/64);

""" + s[b:]

    if mode == "kmajor":
        scale_store = """
        scales[(kb*4+sub)*rows+row] =
            uint8_t(code);
"""
        word_store = """
        const size_t w = kb*8+sub*2;

        data[w*rows+row] = w0;
        data[(w+1)*rows+row] = w1;
"""
    else:
        scale_store = """
        scales[
            (row/8)*(K/16)*8
            + (kb*4+sub)*8
            + row%8
        ] = uint8_t(code);
"""
        word_store = """
        const size_t w =
            (row/8)*(K/8)*8
            + (kb*8+sub*2)*8
            + row%8;

        data[w] = w0;
        data[w+8] = w1;
"""

    s = once(s, "scales[sub] = uint8_t(code);", scale_store)

    s = once(
        s,
        """        auto words = reinterpret_cast<uint32_t*>(
            p+sub*8
        );

        words[0] = w0;
        words[1] = w1;""",
        word_store
    )

    Path(f"bench_cutlass_fp4_{mode}.cu").write_text(s)

    print("Generated:", mode)
