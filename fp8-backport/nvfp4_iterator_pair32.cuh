#include <cassert>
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
    static_assert(ThreadMap::Delta::kContiguous % 16 == 0);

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
            uint32_t p =
                uint32_t(reinterpret_cast<uintptr_t>(
                    iter_.get()))
                - uint32_t(base_);

            // 32 logical packed bytes -> 36 physical bytes.
            uint32_t block = p >> 5;

            unsigned sub = (p >> 3) & 3u;
            unsigned shift = p & 4u;

            uintptr_t raw =
                base_ + uintptr_t(block) * 36u;

            auto scales =
                reinterpret_cast<uint8_t const*>(raw);

            auto qs =
                reinterpret_cast<uint32_t const*>(
                    raw + 4 + sub * 8
                );

            bool valid = iter_.valid();

            uint8_t scale = 0;

            // Raw 36-byte block guarantees 4B alignment,
            // but not necessarily 8B alignment.
            #ifdef FP4_VERIFY_PAIR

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
            frag.hi[i] = side ? word : peer;

            cutlass::arch::global_load<uint8_t,1>(
                scale, scales + sub, valid
            );

            frag.ctrl[i] =
                uint32_t(scale) | (shift << 8);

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
