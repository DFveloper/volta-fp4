from pathlib import Path

src = Path("nvfp4_iterator.cuh").read_text()
header = Path("cutlass_fp4_sm70.cuh").read_text()
bench = Path("bench_cutlass_fp4.cu").read_text()

start = src.index("private:", src.index("class NativeIterator"))
end = src.index("template<int N>\nstruct FoldFragment", start)

impl = r"""
private:
    uint8_t const* row_base_;
    uint32_t row_step_;
    int k_cursor_;
    bool enabled_;

    static constexpr int KTile =
        AdvanceRank == 1
        ? Shape::kColumn
        : Shape::kRow;

    static_assert(KTile % 32 == 0);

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

        const int K =
            AdvanceRank == 1
            ? extent.column()
            : extent.row();

        const int row =
            (AdvanceRank == 1
                ? offset.row()
                : offset.column())
            + t.strided();

        k_cursor_ =
            (AdvanceRank == 1
                ? offset.column()
                : offset.row())
            + t.contiguous();

        uint32_t stride = uint32_t(K/64)*36u;

        row_base_ =
            reinterpret_cast<uint8_t const*>(ptr)
            + uint64_t(row)*stride;

        row_step_ =
            stride * ThreadMap::Delta::kStrided;

        enabled_ = true;
    }

    CUTLASS_DEVICE
    NativeIterator& operator++() {
        k_cursor_ += KTile;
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

        @GUARD@

        constexpr int IC =
            ThreadMap::Iterations::kContiguous;

        constexpr int IS =
            ThreadMap::Iterations::kStrided;

        static_assert(
            Fragment::Groups == IC*IS
        );

        #pragma unroll
        for (int s = 0; s < IS; ++s) {

            auto row = row_base_ + s*row_step_;

            #pragma unroll
            for (int c = 0; c < IC; ++c) {

                const int i = s*IC+c;

                const unsigned k =
                    k_cursor_ +
                    c*ThreadMap::Delta::kContiguous;

                const unsigned sub = (k >> 4) & 3u;
                const unsigned shift = (k & 8u) >> 1;

                auto raw =
                    row + (k >> 6)*36u;

                auto qs =
                    reinterpret_cast<uint32_t const*>(
                        raw + 4 + sub*8
                    );

                uint8_t scale = 0;

                frag.lo[i] = 0;
                frag.hi[i] = 0;

                cutlass::arch::global_load<uint32_t,4>(
                    frag.lo[i], qs, @VALID@
                );

                cutlass::arch::global_load<uint32_t,4>(
                    frag.hi[i], qs+1, @VALID@
                );

                cutlass::arch::global_load<uint8_t,1>(
                    scale, raw+sub, @VALID@
                );

                frag.ctrl[i] =
                    uint32_t(scale) | (shift<<8);
            }
        }
    }
};

"""

for mode in ("direct", "direct_branch"):

    branch = mode == "direct_branch"

    body = impl.replace(
        "@GUARD@",
        """if (!enabled_) {
            frag.clear();
            return;
        }""" if branch else ""
    ).replace(
        "@VALID@",
        "true" if branch else "enabled_"
    )

    Path(f"nvfp4_iterator_{mode}.cuh").write_text(
        src[:start] + body + src[end:]
    )

    h = header.replace(
        '"nvfp4_iterator.cuh"',
        f'"nvfp4_iterator_{mode}.cuh"'
    )

    Path(f"cutlass_fp4_{mode}_sm70.cuh").write_text(h)

    b = bench.replace(
        '"cutlass_fp4_sm70.cuh"',
        f'"cutlass_fp4_{mode}_sm70.cuh"'
    )

    # Reject unsupported shapes before allocation.
    anchor = "    cudaDeviceProp prop;"

    assert b.count(anchor) == 1

    b = b.replace(anchor, """
    if (M%BM || N%BN || K%64 || K%BK ||
        uint64_t(std::max(M,N))*K/64*36
            >= (1ull<<32)) {
        fprintf(stderr,
            "Direct iterator requires aligned shape\\n");
        return 1;
    }

""" + anchor)

    Path(f"bench_cutlass_fp4_{mode}.cu").write_text(b)

    print("Generated:", mode)
