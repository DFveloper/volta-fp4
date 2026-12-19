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


#ifndef FP4_LUT_CONSTANT
#define FP4_LUT_CONSTANT 0
#endif

#if FP4_LUT_CONSTANT
static __device__ __constant__ uint4 scale_lut[256] = {
#else
static __device__ const uint4 scale_lut[256] = {
#endif
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x01000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x01000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x01000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x01000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x01000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x01000000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x01010000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x01010000u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x01010100u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x01010100u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x01010100u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x01010100u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x01010100u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x02010100u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x02010101u, 0x00000000u, 0x00000000u},
    {0x00000000u, 0x02010101u, 0x00000000u, 0x00000000u},
    {0x01000000u, 0x02010101u, 0x00000000u, 0x00000000u},
    {0x01000000u, 0x02020101u, 0x00000000u, 0x00000000u},
    {0x01000000u, 0x02020101u, 0x00000000u, 0x00000000u},
    {0x01000000u, 0x03020101u, 0x00000000u, 0x00000000u},
    {0x01000000u, 0x03020101u, 0x00000000u, 0x00000000u},
    {0x01000000u, 0x03020201u, 0x00000000u, 0x00000000u},
    {0x01010000u, 0x03020201u, 0x00000000u, 0x00000000u},
    {0x01010000u, 0x04020201u, 0x00000000u, 0x00000000u},
    {0x01010000u, 0x04030201u, 0x00000000u, 0x00000000u},
    {0x01010000u, 0x04030202u, 0x00000000u, 0x00000000u},
    {0x01010000u, 0x05030202u, 0x00000000u, 0x00000000u},
    {0x01010000u, 0x05040302u, 0x00000000u, 0x00000000u},
    {0x01010000u, 0x06040302u, 0x00000000u, 0x00000000u},
    {0x02010000u, 0x06040302u, 0x00000000u, 0x00000000u},
    {0x02010100u, 0x07040302u, 0x00000000u, 0x00000000u},
    {0x02010100u, 0x08050402u, 0x00000000u, 0x00000000u},
    {0x02010100u, 0x08060403u, 0x00000000u, 0x00000000u},
    {0x02020100u, 0x09060403u, 0x00000000u, 0x00000000u},
    {0x02020100u, 0x0a060503u, 0x00000000u, 0x00000000u},
    {0x03020100u, 0x0a070504u, 0x00000000u, 0x00000000u},
    {0x03020100u, 0x0b080604u, 0x00000000u, 0x00000000u},
    {0x03020100u, 0x0c080604u, 0x00000000u, 0x00000000u},
    {0x03020100u, 0x0e090704u, 0x00000000u, 0x00000000u},
    {0x04020100u, 0x0f0a0805u, 0x00000000u, 0x00000000u},
    {0x04030100u, 0x100b0806u, 0x00000000u, 0x00000000u},
    {0x04030200u, 0x120c0906u, 0x00000000u, 0x00000000u},
    {0x05030200u, 0x140d0a06u, 0x00000000u, 0x00000000u},
    {0x05040200u, 0x150e0a07u, 0x00000000u, 0x00000000u},
    {0x06040200u, 0x160f0b08u, 0x00000000u, 0x00000000u},
    {0x06040200u, 0x18100c08u, 0x00000000u, 0x00000000u},
    {0x07040200u, 0x1b120e09u, 0x00000000u, 0x00000000u},
    {0x08050200u, 0x1e140f0au, 0x00000000u, 0x00000000u},
    {0x08060300u, 0x2116100bu, 0x00000000u, 0x00000000u},
    {0x09060300u, 0x2418120cu, 0x00000000u, 0x00000000u},
    {0x0a060300u, 0x271a140du, 0x00000000u, 0x00000000u},
    {0x0a070400u, 0x2a1c150eu, 0x00000000u, 0x00000000u},
    {0x0b080400u, 0x2d1e160fu, 0x00000000u, 0x00000000u},
    {0x0c080400u, 0x30201810u, 0x00000000u, 0x00000000u},
    {0x0e090400u, 0x36241b12u, 0x00000000u, 0x00000000u},
    {0x0f0a0500u, 0x3c281e14u, 0x00000000u, 0x00000000u},
    {0x100b0600u, 0x422c2116u, 0x00000000u, 0x00000000u},
    {0x120c0600u, 0x48302418u, 0x00000000u, 0x00000000u},
    {0x140d0600u, 0x4e34271au, 0x00000000u, 0x00000000u},
    {0x150e0700u, 0x54382a1cu, 0x00000000u, 0x00000000u},
    {0x160f0800u, 0x5a3c2d1eu, 0x00000000u, 0x00000000u},
    {0x18100800u, 0x60403020u, 0x00000000u, 0x00000000u},
    {0x1b120900u, 0x6c483624u, 0x00000000u, 0x00000000u},
    {0x1e140a00u, 0x78503c28u, 0x00000000u, 0x00000000u},
    {0x21160b00u, 0x8458422cu, 0x00000000u, 0x00000000u},
    {0x24180c00u, 0x90604830u, 0x00000000u, 0x00000000u},
    {0x271a0d00u, 0x9c684e34u, 0x00000000u, 0x00000000u},
    {0x2a1c0e00u, 0xa8705438u, 0x00000000u, 0x00000000u},
    {0x2d1e0f00u, 0xb4785a3cu, 0x00000000u, 0x00000000u},
    {0x30201000u, 0xc0806040u, 0x00000000u, 0x00000000u},
    {0x36241200u, 0xd8906c48u, 0x00000000u, 0x00000000u},
    {0x3c281400u, 0xf0a07850u, 0x00000000u, 0x00000000u},
    {0x422c1600u, 0x08b08458u, 0x00000000u, 0x01000000u},
    {0x48301800u, 0x20c09060u, 0x00000000u, 0x01000000u},
    {0x4e341a00u, 0x38d09c68u, 0x00000000u, 0x01000000u},
    {0x54381c00u, 0x50e0a870u, 0x00000000u, 0x01000000u},
    {0x5a3c1e00u, 0x68f0b478u, 0x00000000u, 0x01000000u},
    {0x60402000u, 0x8000c080u, 0x00000000u, 0x01010000u},
    {0x6c482400u, 0xb020d890u, 0x00000000u, 0x01010000u},
    {0x78502800u, 0xe040f0a0u, 0x00000000u, 0x01010000u},
    {0x84582c00u, 0x106008b0u, 0x00000000u, 0x02010100u},
    {0x90603000u, 0x408020c0u, 0x00000000u, 0x02010100u},
    {0x9c683400u, 0x70a038d0u, 0x00000000u, 0x02010100u},
    {0xa8703800u, 0xa0c050e0u, 0x00000000u, 0x02010100u},
    {0xb4783c00u, 0xd0e068f0u, 0x00000000u, 0x02010100u},
    {0xc0804000u, 0x00008000u, 0x00000000u, 0x03020101u},
    {0xd8904800u, 0x6040b020u, 0x00000000u, 0x03020101u},
    {0xf0a05000u, 0xc080e040u, 0x00000000u, 0x03020101u},
    {0x08b05800u, 0x20c01060u, 0x01000000u, 0x04020201u},
    {0x20c06000u, 0x80004080u, 0x01000000u, 0x04030201u},
    {0x38d06800u, 0xe04070a0u, 0x01000000u, 0x04030201u},
    {0x50e07000u, 0x4080a0c0u, 0x01000000u, 0x05030201u},
    {0x68f07800u, 0xa0c0d0e0u, 0x01000000u, 0x05030201u},
    {0x80008000u, 0x00000000u, 0x01010000u, 0x06040302u},
    {0xb0209000u, 0xc0806040u, 0x01010000u, 0x06040302u},
    {0xe040a000u, 0x8000c080u, 0x01010000u, 0x07050302u},
    {0x1060b000u, 0x208020c0u, 0x02010000u, 0x08050402u},
    {0x4080c000u, 0x80008000u, 0x02010000u, 0x08060403u},
    {0x70a0d000u, 0xe080e040u, 0x02010000u, 0x08060403u},
    {0xa0c0e000u, 0x40004080u, 0x02010000u, 0x09070503u},
    {0xd0e0f000u, 0xa080a0c0u, 0x02010000u, 0x09070503u},
    {0x00000000u, 0x00000000u, 0x03020100u, 0x0a080604u},
    {0x60402000u, 0xc080c080u, 0x03020100u, 0x0a080604u},
    {0xc0804000u, 0x80008000u, 0x03020100u, 0x0b090705u},
    {0x20c06000u, 0x20802080u, 0x04020100u, 0x0c090805u},
    {0x80008000u, 0x80008000u, 0x04030100u, 0x0c0a0806u},
    {0xe040a000u, 0xe080e080u, 0x04030100u, 0x0c0a0806u},
    {0x4080c000u, 0x40004000u, 0x05030100u, 0x0d0b0907u},
    {0xa0c0e000u, 0xa080a080u, 0x05030100u, 0x0d0b0907u},
    {0x00000000u, 0x00000000u, 0x06040200u, 0x0e0c0a08u},
    {0xc0804000u, 0xc080c080u, 0x06040200u, 0x0e0c0a08u},
    {0x80008000u, 0x80008000u, 0x07050200u, 0x0f0d0b09u},
    {0x2080c000u, 0x20802080u, 0x08050200u, 0x100d0c09u},
    {0x80000000u, 0x80008000u, 0x08060300u, 0x100e0c0au},
    {0xe0804000u, 0xe080e080u, 0x08060300u, 0x100e0c0au},
    {0x40008000u, 0x40004000u, 0x09070300u, 0x110f0d0bu},
    {0xa080c000u, 0xa080a080u, 0x09070300u, 0x110f0d0bu},
    {0x00000000u, 0x00000000u, 0x0a080400u, 0x12100e0cu},
    {0xc0808000u, 0xc080c080u, 0x0a080400u, 0x12100e0cu},
    {0x80000000u, 0x80008000u, 0x0b090500u, 0x13110f0du},
    {0x20808000u, 0x20802080u, 0x0c090500u, 0x1411100du},
    {0x80000000u, 0x80008000u, 0x0c0a0600u, 0x1412100eu},
    {0xe0808000u, 0xe080e080u, 0x0c0a0600u, 0x1412100eu},
    {0x40000000u, 0x40004000u, 0x0d0b0700u, 0x1513110fu},
    {0xa0808000u, 0xa080a080u, 0x0d0b0700u, 0x1513110fu},
    {0x00000000u, 0x00000000u, 0x0e0c0800u, 0x16141210u},
    {0xc0808000u, 0xc080c080u, 0x0e0c0800u, 0x16141210u},
    {0x80000000u, 0x80008000u, 0x0f0d0900u, 0x17151311u},
    {0x20808000u, 0x20802080u, 0x100d0900u, 0x18151411u},
    {0x80000000u, 0x80008000u, 0x100e0a00u, 0x18161412u},
    {0xe0808000u, 0xe080e080u, 0x100e0a00u, 0x18161412u},
    {0x40000000u, 0x40004000u, 0x110f0b00u, 0x19171513u},
    {0xa0808000u, 0xa080a080u, 0x110f0b00u, 0x19171513u},
    {0x00000000u, 0x00000000u, 0x12100c00u, 0x1a181614u},
    {0xc0808000u, 0xc080c080u, 0x12100c00u, 0x1a181614u},
    {0x80000000u, 0x80008000u, 0x13110d00u, 0x1b191715u},
    {0x20808000u, 0x20802080u, 0x14110d00u, 0x1c191815u},
    {0x80000000u, 0x80008000u, 0x14120e00u, 0x1c1a1816u},
    {0xe0808000u, 0xe080e080u, 0x14120e00u, 0x1c1a1816u},
    {0x40000000u, 0x40004000u, 0x15130f00u, 0x1d1b1917u},
    {0xa0808000u, 0xa080a080u, 0x15130f00u, 0x1d1b1917u},
    {0x00000000u, 0x00000000u, 0x16141000u, 0x1e1c1a18u},
    {0xc0808000u, 0xc080c080u, 0x16141000u, 0x1e1c1a18u},
    {0x80000000u, 0x80008000u, 0x17151100u, 0x1f1d1b19u},
    {0x20808000u, 0x20802080u, 0x18151100u, 0x201d1c19u},
    {0x80000000u, 0x80008000u, 0x18161200u, 0x201e1c1au},
    {0xe0808000u, 0xe080e080u, 0x18161200u, 0x201e1c1au},
    {0x40000000u, 0x40004000u, 0x19171300u, 0x211f1d1bu},
    {0xa0808000u, 0xa080a080u, 0x19171300u, 0x211f1d1bu},
    {0x00000000u, 0x00000000u, 0x1a181400u, 0x22201e1cu},
    {0xc0808000u, 0xc080c080u, 0x1a181400u, 0x22201e1cu},
    {0x80000000u, 0x80008000u, 0x1b191500u, 0x23211f1du},
    {0x20808000u, 0x20802080u, 0x1c191500u, 0x2421201du},
    {0x80000000u, 0x80008000u, 0x1c1a1600u, 0x2422201eu},
    {0xe0808000u, 0xe080e080u, 0x1c1a1600u, 0x2422201eu},
    {0x40000000u, 0x40004000u, 0x1d1b1700u, 0x2523211fu},
    {0xa0808000u, 0xa080a080u, 0x1d1b1700u, 0x2523211fu},
    {0x00000000u, 0x00000000u, 0x1e1c1800u, 0x26242220u},
    {0xc0808000u, 0xc080c080u, 0x1e1c1800u, 0x26242220u},
    {0x80000000u, 0x80008000u, 0x1f1d1900u, 0x27252321u},
    {0x20808000u, 0x20802080u, 0x201d1900u, 0x28252421u},
    {0x80000000u, 0x80008000u, 0x201e1a00u, 0x28262422u},
    {0xe0808000u, 0xe080e080u, 0x201e1a00u, 0x28262422u},
    {0x40000000u, 0x40004000u, 0x211f1b00u, 0x29272523u},
    {0xa0808000u, 0xa080a080u, 0x211f1b00u, 0x29272523u},
    {0x00000000u, 0x00000000u, 0x22201c00u, 0x2a282624u},
    {0xc0808000u, 0xc080c080u, 0x22201c00u, 0x2a282624u},
    {0x80000000u, 0x80008000u, 0x23211d00u, 0x2b292725u},
    {0x20808000u, 0x20802080u, 0x24211d00u, 0x2c292825u},
    {0x80000000u, 0x80008000u, 0x24221e00u, 0x2c2a2826u},
    {0xe0808000u, 0xe080e080u, 0x24221e00u, 0x2c2a2826u},
    {0x40000000u, 0x40004000u, 0x25231f00u, 0x2d2b2927u},
    {0xa0808000u, 0xa080a080u, 0x25231f00u, 0x2d2b2927u},
    {0x00000000u, 0x00000000u, 0x26242000u, 0x2e2c2a28u},
    {0xc0808000u, 0xc080c080u, 0x26242000u, 0x2e2c2a28u},
    {0x80000000u, 0x80008000u, 0x27252100u, 0x2f2d2b29u},
    {0x20808000u, 0x20802080u, 0x28252100u, 0x302d2c29u},
    {0x80000000u, 0x80008000u, 0x28262200u, 0x302e2c2au},
    {0xe0808000u, 0xe080e080u, 0x28262200u, 0x302e2c2au},
    {0x40000000u, 0x40004000u, 0x29272300u, 0x312f2d2bu},
    {0xa0808000u, 0xa080a080u, 0x29272300u, 0x312f2d2bu},
    {0x00000000u, 0x00000000u, 0x2a282400u, 0x32302e2cu},
    {0xc0808000u, 0xc080c080u, 0x2a282400u, 0x32302e2cu},
    {0x80000000u, 0x80008000u, 0x2b292500u, 0x33312f2du},
    {0x20808000u, 0x20802080u, 0x2c292500u, 0x3431302du},
    {0x80000000u, 0x80008000u, 0x2c2a2600u, 0x3432302eu},
    {0xe0808000u, 0xe080e080u, 0x2c2a2600u, 0x3432302eu},
    {0x40000000u, 0x40004000u, 0x2d2b2700u, 0x3533312fu},
    {0xa0808000u, 0xa080a080u, 0x2d2b2700u, 0x3533312fu},
    {0x00000000u, 0x00000000u, 0x2e2c2800u, 0x36343230u},
    {0xc0808000u, 0xc080c080u, 0x2e2c2800u, 0x36343230u},
    {0x80000000u, 0x80008000u, 0x2f2d2900u, 0x37353331u},
    {0x20808000u, 0x20802080u, 0x302d2900u, 0x38353431u},
    {0x80000000u, 0x80008000u, 0x302e2a00u, 0x38363432u},
    {0xe0808000u, 0xe080e080u, 0x302e2a00u, 0x38363432u},
    {0x40000000u, 0x40004000u, 0x312f2b00u, 0x39373533u},
    {0xa0808000u, 0xa080a080u, 0x312f2b00u, 0x39373533u},
    {0x00000000u, 0x00000000u, 0x32302c00u, 0x3a383634u},
    {0xc0808000u, 0xc080c080u, 0x32302c00u, 0x3a383634u},
    {0x80000000u, 0x80008000u, 0x33312d00u, 0x3b393735u},
    {0x20808000u, 0x20802080u, 0x34312d00u, 0x3c393835u},
    {0x80000000u, 0x80008000u, 0x34322e00u, 0x3c3a3836u},
    {0xe0808000u, 0xe080e080u, 0x34322e00u, 0x3c3a3836u},
    {0x40000000u, 0x40004000u, 0x35332f00u, 0x3d3b3937u},
    {0xa0808000u, 0xa080a080u, 0x35332f00u, 0x3d3b3937u},
    {0x00000000u, 0x00000000u, 0x36343000u, 0x3e3c3a38u},
    {0xc0808000u, 0xc080c080u, 0x36343000u, 0x3e3c3a38u},
    {0x80000000u, 0x80008000u, 0x37353100u, 0x3f3d3b39u},
    {0x20808000u, 0x20802080u, 0x38353100u, 0x403d3c39u},
    {0x80000000u, 0x80008000u, 0x38363200u, 0x403e3c3au},
    {0xe0808000u, 0xe080e080u, 0x38363200u, 0x403e3c3au},
    {0x40000000u, 0x40004000u, 0x39373300u, 0x413f3d3bu},
    {0xa0808000u, 0xa080a080u, 0x39373300u, 0x413f3d3bu},
    {0x00000000u, 0x00000000u, 0x3a383400u, 0x42403e3cu},
    {0xc0808000u, 0xc080c080u, 0x3a383400u, 0x42403e3cu},
    {0x80000000u, 0x80008000u, 0x3b393500u, 0x43413f3du},
    {0x20808000u, 0x20802080u, 0x3c393500u, 0x4441403du},
    {0x80000000u, 0x80008000u, 0x3c3a3600u, 0x4442403eu},
    {0xe0808000u, 0xe080e080u, 0x3c3a3600u, 0x4442403eu},
    {0x40000000u, 0x40004000u, 0x3d3b3700u, 0x4543413fu},
    {0xa0808000u, 0xa080a080u, 0x3d3b3700u, 0x4543413fu},
    {0x00000000u, 0x00000000u, 0x3e3c3800u, 0x46444240u},
    {0xc0808000u, 0xc080c080u, 0x3e3c3800u, 0x46444240u},
    {0x80000000u, 0x80008000u, 0x3f3d3900u, 0x47454341u},
    {0x20808000u, 0x20802080u, 0x403d3900u, 0x48454441u},
    {0x80000000u, 0x80008000u, 0x403e3a00u, 0x48464442u},
    {0xe0808000u, 0xe080e080u, 0x403e3a00u, 0x48464442u},
    {0x40000000u, 0x40004000u, 0x413f3b00u, 0x49474543u},
    {0xa0808000u, 0xa080a080u, 0x413f3b00u, 0x49474543u},
    {0x00000000u, 0x00000000u, 0x42403c00u, 0x4a484644u},
    {0xc0808000u, 0xc080c080u, 0x42403c00u, 0x4a484644u},
    {0x80000000u, 0x80008000u, 0x43413d00u, 0x4b494745u},
    {0x20808000u, 0x20802080u, 0x44413d00u, 0x4c494845u},
    {0x80000000u, 0x80008000u, 0x44423e00u, 0x4c4a4846u},
    {0xe0808000u, 0xe080e080u, 0x44423e00u, 0x4c4a4846u},
    {0x40000000u, 0x40004000u, 0x45433f00u, 0x4d4b4947u},
    {0xa0808000u, 0xa080a080u, 0x45433f00u, 0x4d4b4947u},
    {0x00000000u, 0x00000000u, 0x7c7c7cfeu, 0x7c7c7c7cu},
    {0x80808080u, 0x80808080u, 0x7e7e7e7eu, 0x7e7e7e7eu},
    {0x00000000u, 0x00000000u, 0x7f7f7f7fu, 0x7f7f7f7fu},
    {0x80808080u, 0x80808080u, 0x7f7f7f7fu, 0x7f7f7f7fu},
    {0x00000000u, 0x00000000u, 0x7e7e7e7eu, 0x7e7e7e7eu},
    {0x80808080u, 0x80808080u, 0x7e7e7e7eu, 0x7e7e7e7eu},
    {0x00000000u, 0x00000000u, 0x7f7f7f7fu, 0x7f7f7f7fu},
    {0x80808080u, 0x80808080u, 0x7f7f7f7fu, 0x7f7f7f7fu},
};

CUTLASS_DEVICE
uint4 load_scale_lut(uint32_t q) {
#if FP4_LUT_CONSTANT
    return scale_lut[q];
#else
    return __ldg(&scale_lut[q]);
#endif
}

CUTLASS_DEVICE
void scaled_embed4(
    uint32_t x,
    uint4 const& lut,
    uint32_t& a,
    uint32_t& b
) {
    uint32_t sel = x & 0x7777u;

    uint32_t lo = __byte_perm(
        lut.x, lut.y, sel
    );

    uint32_t hi = __byte_perm(
        lut.z, lut.w, sel
    );

    uint32_t sign;

    asm(
        "prmt.b32 %0, %1, %1, %2;"
        : "=r"(sign)
        : "r"(0x80808080u), "r"(x)
    );

    hi |= (sign << 7) & 0x80808080u;

    a = __byte_perm(lo, hi, 0x5140);
    b = __byte_perm(lo, hi, 0x7362);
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

            uint4 lut = load_scale_lut(
                src.scales[g]
            );

            uint32_t a,b,c,d;

            scaled_embed4(x, lut, a, b);
            scaled_embed4(x >> 16, lut, c, d);

            uint32_t r[4] = {a,b,c,d};

            #pragma unroll
            for (int j=0; j<4; ++j) {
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
