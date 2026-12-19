from pathlib import Path

def once(s, a, b):
    assert s.count(a) == 1, repr(a)
    return s.replace(a, b, 1)

impl = r"""
private:
    uint8_t const* data_;
    uint8_t const* scale_;

    uint32_t data_step_;
    uint32_t scale_step_;

    bool enabled_;

    static constexpr int KTile =
        AdvanceRank == 1
        ? Shape::kColumn
        : Shape::kRow;

    static_assert(KTile % 16 == 0);
    static_assert(
        ThreadMap::Delta::kContiguous % 16 == 0
    );

public:
    CUTLASS_DEVICE
    NativeIterator(
        Params const& params,
        Pointer ptr,
        TensorCoord extent,
        int tid,
        TensorCoord const& offset,
        int const* indices = nullptr
    ) {
        auto t = ThreadMap::initial_offset(tid);

        const int K = AdvanceRank == 1
            ? extent.column() : extent.row();

        const int rows = AdvanceRank == 1
            ? extent.row() : extent.column();

        const int row = (
            AdvanceRank == 1
            ? offset.row() : offset.column()
        ) + t.strided();

        const int k = (
            AdvanceRank == 1
            ? offset.column() : offset.row()
        ) + t.contiguous();

        auto base =
            reinterpret_cast<uint8_t const*>(ptr);

        data_ = base
            + uint64_t(row)*(K/2)
            + k/2;

        scale_ = base
            + uint64_t(rows)*(K/2)
            + uint64_t(row)*(K/16)
            + k/16;

        data_step_ =
            uint32_t(K/2)
            * ThreadMap::Delta::kStrided;

        scale_step_ =
            uint32_t(K/16)
            * ThreadMap::Delta::kStrided;

        enabled_ = true;
    }

    CUTLASS_DEVICE
    NativeIterator& operator++() {
        data_ += KTile/2;
        scale_ += KTile/16;
        return *this;
    }

    CUTLASS_DEVICE
    void clear_mask(bool enable = true) {
        enabled_ = enabled_ && !enable;
    }

    CUTLASS_DEVICE
    void enable_mask() {
        enabled_ = true;
    }

    CUTLASS_DEVICE
    void load(Fragment& frag) {

        if (!enabled_) {
            frag.clear();
            return;
        }

        constexpr int IC =
            ThreadMap::Iterations::kContiguous;

        constexpr int IS =
            ThreadMap::Iterations::kStrided;

        constexpr int DC =
            ThreadMap::Delta::kContiguous;

        static_assert(
            Fragment::Groups == IC*IS
        );

        #pragma unroll
        for (int s=0; s<IS; ++s) {

            auto d = data_ + s*data_step_;
            auto sc = scale_ + s*scale_step_;

            #pragma unroll
            for (int c=0; c<IC; ++c) {

                const int i = s*IC+c;

                uint8_t scale;

                cutlass::arch::global_load<uint32_t,4>(
                    frag.words[i],
                    d+c*(DC/2),
                    true
                );

                cutlass::arch::global_load<uint8_t,1>(
                    scale,
                    sc+c*(DC/16),
                    true
                );

                frag.scales[i] = scale;
            }
        }
    }
};

"""

for mode in ("nibble", "brev"):

    old = f"packed_{mode}"
    new = f"plane_{mode}"

    s = Path(
        f"nvfp4_iterator_{old}.cuh"
    ).read_text()

    a = s.index(
        "private:",
        s.index("class NativeIterator")
    )

    b = s.index(
        "template<int N>\nstruct FoldFragment",
        a
    )

    Path(
        f"nvfp4_iterator_{new}.cuh"
    ).write_text(s[:a] + impl + s[b:])

    h = Path(
        f"cutlass_fp4_{old}_sm70.cuh"
    ).read_text()

    h = once(
        h,
        f'"nvfp4_iterator_{old}.cuh"',
        f'"nvfp4_iterator_{new}.cuh"'
    )

    Path(
        f"cutlass_fp4_{new}_sm70.cuh"
    ).write_text(h)

    s = Path(
        f"bench_cutlass_fp4_{old}.cu"
    ).read_text()

    s = once(
        s,
        f'"cutlass_fp4_{old}_sm70.cuh"',
        f'"cutlass_fp4_{new}_sm70.cuh"'
    )

    s = once(
        s,
        """uint8_t* p =
        reinterpret_cast<uint8_t*>(dst)
        + i*36;""",
        """uint8_t* base =
        reinterpret_cast<uint8_t*>(dst);

    uint8_t* p = base + i*32;

    uint8_t* scales =
        base + blocks*32 + i*4;"""
    )

    s = once(
        s,
        "p[sub] = uint8_t(code);",
        "scales[sub] = uint8_t(code);"
    )

    s = once(
        s,
        "p+4+sub*8",
        "p+sub*8"
    )

    Path(
        f"bench_cutlass_fp4_{new}.cu"
    ).write_text(s)

    print("Generated:", new)
