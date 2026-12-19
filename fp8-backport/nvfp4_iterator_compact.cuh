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

    CUTLASS_DEVICE
    void clear() {
        #pragma unroll
        for (int i = 0; i < Groups; ++i) {
            lo[i] = 0;
            hi[i] = 0;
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
    AccessIterator iter_;
    uintptr_t base_;

public:
    CUTLASS_DEVICE
    NativeIterator(
        Params const& params,
        Pointer ptr,
        TensorCoord extent,
        int tid,
        TensorCoord const& offset,
        int const* indices = nullptr
    ):
        iter_(params, ptr, extent, tid, offset, indices),
        base_(reinterpret_cast<uintptr_t>(ptr))
    {}

    CUTLASS_DEVICE
    NativeIterator& operator++() {
        if constexpr (AdvanceRank == 0) {
            iter_.add_tile_offset(TensorCoord(1, 0));
        } else {
            iter_.add_tile_offset(TensorCoord(0, 1));
        }
        return *this;
    }

    CUTLASS_DEVICE
    void clear_mask(bool enable = true) {
        iter_.clear_mask(enable);
    }

    CUTLASS_DEVICE
    void enable_mask() {
        iter_.enable_mask();
    }

    CUTLASS_DEVICE
    void get_mask(Mask& mask) {
        iter_.get_mask(mask);
    }

    CUTLASS_DEVICE
    void set_mask(Mask const& mask) {
        iter_.set_mask(mask);
    }

    CUTLASS_DEVICE
    void load(Fragment& frag) {

        #pragma unroll
        for (int i = 0; i < Fragment::Groups; ++i) {

            iter_.set_iteration_index(i);

            // Logical packed byte offset.
            uintptr_t p =
                reinterpret_cast<uintptr_t>(iter_.get())
                - base_;

            // 32 logical packed bytes -> 36 physical bytes.
            uintptr_t block = p >> 5;

            unsigned sub = (p >> 3) & 3u;
            unsigned shift = p & 4u;

            uintptr_t raw =
                base_ + block * 36u;

            auto scales =
                reinterpret_cast<uint8_t const*>(raw);

            auto qs =
                reinterpret_cast<uint32_t const*>(
                    raw + 4 + sub * 8
                );

            bool valid = iter_.valid();

            uint8_t scale = 0;

            frag.lo[i] = 0;
            frag.hi[i] = 0;

            // Raw 36-byte block guarantees 4B alignment,
            // but not necessarily 8B alignment.
            cutlass::arch::global_load<uint32_t,4>(
                frag.lo[i], qs, valid
            );

            cutlass::arch::global_load<uint32_t,4>(
                frag.hi[i], qs + 1, valid
            );

            cutlass::arch::global_load<uint8_t,1>(
                scale, scales + sub, valid
            );

            // Select the required eight nibbles.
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
            frag.hi[i] = hi;

            ++iter_;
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

            uint32_t lo = src.lo[g];
            uint32_t hi = src.hi[g];

            uint32_t scale =
                  ((lo >> 4) & 0x0fu)
                | ((lo >> 8) & 0xf0u);

            // E2M1 -> FP16 scaled by 2^-14.
            uint32_t a =
                ((lo & 0x08080808u) << 4) |
                ((lo & 0x07070707u) << 1);

            uint32_t b =
                ((hi & 0x08080808u) << 4) |
                ((hi & 0x07070707u) << 1);

            uint32_t s = fold_scale(scale);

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
