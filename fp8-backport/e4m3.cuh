#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

__host__ __device__ constexpr
uint16_t embed_ref(uint8_t x) {
    return ((uint16_t(x) & 0x80u) << 8)
         | ((uint16_t(x) & 0x7fu) << 7);
}

// FP8 x4 -> FP16 x4
// Each embedded value = actual FP8 * 2^-8
__device__ __forceinline__
void embed4(uint32_t x, uint32_t &a, uint32_t &b) {
    asm(
        "{ .reg .b32 p, q;\n\t"
        "prmt.b32 p, %2, 0, 0x9180;\n\t"
        "prmt.b32 q, %2, 0, 0xB3A2;\n\t"
        "shl.b32 p, p, 7;\n\t"
        "shl.b32 q, q, 7;\n\t"
        "and.b32 %0, p, 0xBF80BF80;\n\t"
        "and.b32 %1, q, 0xBF80BF80;\n\t"
        "}"
        : "=r"(a), "=r"(b)
        : "r"(x)
    );
}

__device__ __forceinline__
void mma884(
    float (&c)[8],
    uint32_t a0, uint32_t a1,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, "
        "{%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]),
          "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]),
          "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1),
          "r"(b0), "r"(b1)
    );
}
