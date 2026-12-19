#pragma once

#include <cstdint>
#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/arch/memory.h>
#include <cutlass/transform/threadblock/predicated_tile_access_iterator.h>

namespace volta_fp4 {

using Q4 = cutlass::uint4b_t;

CUTLASS_DEVICE
uint32_t mul2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;"
        : "=r"(r) : "r"(a), "r"(b));
    return r;
}

// E4M3 scale * 128, broadcast to half2.
CUTLASS_DEVICE
uint32_t fold_scale(uint32_t code) {
    code &= 127u;
    code = code == 127u ? 0u : code;

    return mul2(
        code * 0x00800080u,
        0x78007800u
    );
}

// Eight logical FP4 elements per access.
// Raw NVFP4 uses low/high nibbles of eight bytes.
template<int N>
struct RawFragment {
    static_assert(N % 8 == 0);

    static constexpr int kElements = N;
    static constexpr int Groups = N / 8;

    uint32_t lo[Groups];
    uint32_t hi[Groups];
    uint32_t ctrl[Groups];

    CUTLASS_DEVICE
    void clear() {
        #pragma unroll
        for (int i = 0; i < Groups; ++i) {
            lo[i] = 0;
            hi[i] = 0;
            ctrl[i] = 0;
        }
    }
};

template<
    typename Shape_,
    typename Element_,
    typename Layout_,
    int AdvanceRank,
    typename ThreadMap_,
    int Alignment
>
class NativeIterator {
public:
    using Shape = Shape_;
    using Element = Element_;
    using Layout = Layout_;
    using ThreadMap = ThreadMap_;

    using Pointer = Element*;
    using TensorCoord = typename Layout::TensorCoord;
    using TensorRef = cutlass::TensorRef<Element, Layout>;

    static_assert(Alignment == 8);
    static_assert(ThreadMap::kElementsPerAccess == 8);

    using AccessType =
        cutlass::AlignedArray<Element, 8, 4>;

    static_assert(sizeof(AccessType) == 4);

    using AccessIterator =
        cutlass::transform::threadblock::
        PredicatedTileAccessIterator<
            Shape,
            Element,
            Layout,
            AdvanceRank,
            ThreadMap,
            AccessType
        >;

    using Params = typename AccessIterator::Params;
    using Mask = typename AccessIterator::Mask;

    using Fragment = RawFragment<
        ThreadMap::Iterations::kCount *
        ThreadMap::kElementsPerAccess
    >;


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
    void load_body(Fragment& frag) {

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

                if constexpr (VEC64) {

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
                }

                cutlass::arch::global_load<uint8_t,1>(
                    scale, raw+sub, true
                );

                frag.ctrl[i] =
                    uint32_t(scale) | (shift<<8);
            }
        }
    }
};

template<int N>
struct FoldFragment {
    using Input = RawFragment<N>;
    using Output = cutlass::Array<cutlass::half_t,N>;

    CUTLASS_DEVICE
    Output operator()(Input const& src) const {

        Output dst;

        #pragma unroll
        for (int g = 0; g < N/8; ++g) {

            unsigned shift = src.ctrl[g] >> 8;

            uint32_t lo = src.lo[g] >> shift;
            uint32_t hi = src.hi[g] >> shift;

            // E2M1 -> FP16 scaled by 2^-14.
            uint32_t a =
                ((lo & 0x08080808u) << 4) |
                ((lo & 0x07070707u) << 1);

            uint32_t b =
                ((hi & 0x08080808u) << 4) |
                ((hi & 0x07070707u) << 1);

            uint32_t s = fold_scale(src.ctrl[g]);

            uint32_t r[4] = {
                mul2(__byte_perm(a,0u,0x1404),s),
                mul2(__byte_perm(a,0u,0x3424),s),
                mul2(__byte_perm(b,0u,0x1404),s),
                mul2(__byte_perm(b,0u,0x3424),s)
            };

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dst[g*8+j*2] =
                    cutlass::half_t::bitcast(
                        uint16_t(r[j])
                    );

                dst[g*8+j*2+1] =
                    cutlass::half_t::bitcast(
                        uint16_t(r[j] >> 16)
                    );
            }
        }

        return dst;
    }
};

} // namespace volta_fp4
