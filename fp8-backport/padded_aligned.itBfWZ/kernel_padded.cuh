
#pragma once

#ifndef FP4_MASK_A
#define FP4_MASK_A 1
#endif

#ifndef FP4_MASK_B
#define FP4_MASK_B 1
#endif


#include "iterator_padded.cuh"
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/threadblock/mma_pipelined.h>

namespace cutlass {
namespace gemm {
namespace threadblock {

template<
    typename ThreadblockShape,
    typename WarpShape
>
struct DefaultMma<
    cutlass::uint4b_t,
    layout::RowMajor,
    8,

    cutlass::uint4b_t,
    layout::ColumnMajor,
    8,

    float,
    layout::RowMajor,

    arch::OpClassTensorOp,
    arch::Sm70,

    ThreadblockShape,
    WarpShape,
    GemmShape<8,8,4>,

    2,
    arch::OpMultiplyAdd,
    false
> {

    // Reuse the original FP16 SM70 configuration.
    using BaseMma = DefaultMma<
        half_t,layout::RowMajor,8,
        half_t,layout::ColumnMajor,8,
        float,layout::RowMajor,
        arch::OpClassTensorOp,arch::Sm70,
        ThreadblockShape,WarpShape,
        GemmShape<8,8,4>,
        2,arch::OpMultiplyAdd,false
    >;

    using MmaCore = typename BaseMma::MmaCore;

    // Only global operands are changed to 8-bit.
    using IteratorA =
        volta_fp4::NativeIterator<
            MatrixShape<
                ThreadblockShape::kM,
                ThreadblockShape::kK>,
            cutlass::uint4b_t,
            layout::RowMajor,
            1,
            typename MmaCore::IteratorThreadMapA,
            8,
        bool(FP4_MASK_A)
        >;

    using IteratorB =
        volta_fp4::NativeIterator<
            MatrixShape<
                ThreadblockShape::kK,
                ThreadblockShape::kN>,
            cutlass::uint4b_t,
            layout::ColumnMajor,
            0,
            typename MmaCore::IteratorThreadMapB,
            8,
        bool(FP4_MASK_B)
        >;

    using TransformA = volta_fp4::FoldFragment<
        IteratorA::Fragment::kElements>;

    using TransformB = volta_fp4::FoldFragment<
        IteratorB::Fragment::kElements>;

    // Reuse CUTLASS pipeline, shared-memory layout,
    // warp MMA, and accumulator.
    using ThreadblockMma = MmaPipelined<
        typename MmaCore::Shape,
        IteratorA,
        typename MmaCore::SmemIteratorA,
        IteratorB,
        typename MmaCore::SmemIteratorB,
        float,
        layout::RowMajor,
        typename MmaCore::MmaPolicy,
        TransformA,
        TransformB
    >;
};

} // namespace threadblock
} // namespace gemm
} // namespace cutlass


#if FP4_MASK_A || FP4_MASK_B
#error Padded iterator must use mask specialization 00
#endif
