
#ifndef FP4_R2P_MODE
#define FP4_R2P_MODE 0
#endif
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
    unsigned row_mask_;
    bool full_tile_;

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

        const int tile_start =
            AdvanceRank == 1
            ? offset.row()
            : offset.column();

        constexpr int TileRows =
            AdvanceRank == 1
            ? Shape::kRow
            : Shape::kColumn;

        full_tile_ =
            tile_start + TileRows <= rows;

        row_mask_ = 0;

        #pragma unroll
        for (int i=0; i<4; ++i) {

            int r =
                row + i*ThreadMap::Delta::kStrided;

            row_mask_ |=
                unsigned(r < rows) << i;
        }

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

        static_assert(Fragment::Groups == 4);
        static_assert(
            ThreadMap::Iterations::kContiguous == 1
        );
        static_assert(
            ThreadMap::Iterations::kStrided == 4
        );

        if (!enabled_) {
            frag.clear();
            return;
        }


        // CTA-uniform interior fast path.
        if (full_tile_) {

            #pragma unroll
            for (int i=0; i<4; ++i) {

                uint8_t scale;

                cutlass::arch::global_load<uint32_t,4>(
                    frag.words[i],
                    data_ + i*data_step_,
                    true
                );

                cutlass::arch::global_load<uint8_t,1>(
                    scale,
                    scale_ + i*scale_step_,
                    true
                );

                frag.scales[i] = scale;
            }

            return;
        }

#if FP4_R2P_MODE == 0

        #pragma unroll
        for (int i=0; i<4; ++i) {

            bool valid =
                (row_mask_ & (1u<<i)) != 0;

            uint8_t scale = 0;
            frag.words[i] = 0;

            cutlass::arch::global_load<uint32_t,4>(
                frag.words[i],
                data_ + i*data_step_,
                valid
            );

            cutlass::arch::global_load<uint8_t,1>(
                scale,
                scale_ + i*scale_step_,
                valid
            );

            frag.scales[i] = scale;
        }

#else

        asm volatile(
            "{\n"
            ".reg .pred p<4>;\n"
            ".reg .b32 t<4>;\n"
            ".reg .b32 w<4>;\n"
            ".reg .b32 s<4>;\n"
            "mov.b32 w0, 0;\n"
            "mov.b32 s0, 0;\n"
            "mov.b32 w1, 0;\n"
            "mov.b32 s1, 0;\n"
            "mov.b32 w2, 0;\n"
            "mov.b32 s2, 0;\n"
            "mov.b32 w3, 0;\n"
            "mov.b32 s3, 0;\n"
            "and.b32 t0, %16, 1;\n"
            "and.b32 t1, %16, 2;\n"
            "and.b32 t2, %16, 4;\n"
            "and.b32 t3, %16, 8;\n"
            "setp.ne.b32 p0, t0, 0;\n"
            "setp.ne.b32 p1, t1, 0;\n"
            "setp.ne.b32 p2, t2, 0;\n"
            "setp.ne.b32 p3, t3, 0;\n"
            "@p0 ld.global.u32 w0, [%8];\n"
            "@p0 ld.global.u8 s0, [%12];\n"
            "@p1 ld.global.u32 w1, [%9];\n"
            "@p1 ld.global.u8 s1, [%13];\n"
            "@p2 ld.global.u32 w2, [%10];\n"
            "@p2 ld.global.u8 s2, [%14];\n"
            "@p3 ld.global.u32 w3, [%11];\n"
            "@p3 ld.global.u8 s3, [%15];\n"
            "mov.b32 %0, w0;\n"
            "mov.b32 %4, s0;\n"
            "mov.b32 %1, w1;\n"
            "mov.b32 %5, s1;\n"
            "mov.b32 %2, w2;\n"
            "mov.b32 %6, s2;\n"
            "mov.b32 %3, w3;\n"
            "mov.b32 %7, s3;\n"
            "}\n"

            : "=r"(frag.words[0]),
              "=r"(frag.words[1]),
              "=r"(frag.words[2]),
              "=r"(frag.words[3]),
              "=r"(frag.scales[0]),
              "=r"(frag.scales[1]),
              "=r"(frag.scales[2]),
              "=r"(frag.scales[3])

            : "l"(data_),
              "l"(data_ + data_step_),
              "l"(data_ + 2*data_step_),
              "l"(data_ + 3*data_step_),

              "l"(scale_),
              "l"(scale_ + scale_step_),
              "l"(scale_ + 2*scale_step_),
              "l"(scale_ + 3*scale_step_),

              "r"(row_mask_)

            : "memory"
        );

#endif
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
        for (int g=0; g<N/8; ++g) {

            uint32_t x = src.words[g];
            uint32_t s = fold_scale(src.scales[g]);

            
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
