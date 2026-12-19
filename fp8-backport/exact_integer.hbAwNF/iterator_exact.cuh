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
    return code * 0x00800080u;
}

// Eight logical FP4 elements per access.
// Raw NVFP4 uses low/high nibbles of eight bytes.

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
    uint8_t const* data_;
    uint8_t const* scale_;

    uint32_t data_step_;
    uint32_t scale_step_;
    uint32_t data_kstep_;
    uint32_t scale_kstep_;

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

        enabled_ = true;
    }

    CUTLASS_DEVICE
    NativeIterator& operator++() {
        data_ += (KTile/8)*data_kstep_;
        scale_ += (KTile/16)*scale_kstep_;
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
                    d+c*(DC/8)*data_kstep_,
                    true
                );

                cutlass::arch::global_load<uint8_t,1>(
                    scale,
                    sc+c*(DC/16)*scale_kstep_,
                    true
                );

                frag.scales[i] = scale;
            }
        }
    }
};


struct ExactScale {
    uint32_t base, delta, valid;
};

CUTLASS_DEVICE
ExactScale exact_scale(uint32_t q) {
    const uint32_t b =
        q ? (q << 7) - 0x2800u : 0x0400u;

    const uint32_t sig = 1024u + (b & 1023u);
    const uint32_t p = (sig * 3u) >> 1;

    const uint32_t alt =
        (b & 0x7c00u) +
        (p < 2048u ? p - 1024u : p >> 1);

    const uint32_t b2 =
        (b - 1024u) * 0x00010001u;
    const uint32_t a2 =
        (alt - 1024u) * 0x00010001u;

    return {b2, b2 ^ a2, 0u - uint32_t(q != 0)};
}

CUTLASS_DEVICE
uint32_t exact_decode(uint32_t r, ExactScale const& s) {
    const uint32_t e = r & 0x0c000c00u;
    const uint32_t m = r & 0x0e000e00u;

    const uint32_t select =
        (((e + 0x0c000c00u) &
          (r << 3) &
          0x10001000u) >> 12) * 0xffffu;

    const uint32_t nonzero =
        (((m + 0x0e000e00u) &
          0x10001000u) >> 12) * 0xffffu;

    const uint32_t v =
        (s.base ^ (s.delta & select)) + e;

    return (v & nonzero & s.valid)
         | (r & 0x80008000u);
}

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
            ExactScale s = exact_scale(src.scales[g]);

            
            constexpr uint32_t mask =
                0x8e008e00u;

            uint32_t rev = __brev(x);

            uint32_t r[4] = {
                x & mask,
                __byte_perm(x,0u,0x2404) & mask,
                rev & mask,
                __byte_perm(rev,0u,0x2404) & mask
            };


            #pragma unroll
            for (int j=0; j<4; ++j) {

                uint32_t h = exact_decode(r[j], s);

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
