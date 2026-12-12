#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

__device__ __forceinline__
uint32_t lop3_xor_and(
    uint32_t a, uint32_t b, uint32_t c
) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x6a;"
        : "=r"(r)
        : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__
uint4 expand_bytes(uint32_t lo, uint32_t hi) {
    return make_uint4(
        __byte_perm(lo, 0u, 0x1404),
        __byte_perm(lo, 0u, 0x3424),
        __byte_perm(hi, 0u, 0x1404),
        __byte_perm(hi, 0u, 0x3424)
    );
}

__device__ __forceinline__
uint4 decode_or(uint32_t x) {
    uint32_t lo =
        ((x << 1) & 0x0E0E0E0Eu) |
        ((x << 4) & 0x80808080u);

    uint32_t hi =
        ((x >> 3) & 0x0E0E0E0Eu) |
        (x & 0x80808080u);

    return expand_bytes(lo, hi);
}

__device__ __forceinline__
uint4 decode_xor(uint32_t x) {
    uint32_t lo = lop3_xor_and(
        x << 4,
        0x80808080u,
        (x << 1) & 0x0E0E0E0Eu
    );

    uint32_t hi = lop3_xor_and(
        x,
        0x80808080u,
        (x >> 3) & 0x0E0E0E0Eu
    );

    return expand_bytes(lo, hi);
}

extern "C" __global__
void kernel_or(const uint32_t *x, uint4 *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = decode_or(x[i]);
}

extern "C" __global__
void kernel_xor(const uint32_t *x, uint4 *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = decode_xor(x[i]);
}

uint32_t embed(uint32_t q) {
    return ((q & 8u) << 12) |
           ((q & 7u) << 9);
}

uint4 reference(uint32_t x) {
    uint32_t q[8];

    for (int i = 0; i < 4; ++i) {
        q[i] = (x >> (8*i)) & 15;
        q[i+4] = (x >> (8*i+4)) & 15;
    }

    return make_uint4(
        embed(q[0]) | (embed(q[1]) << 16),
        embed(q[2]) | (embed(q[3]) << 16),
        embed(q[4]) | (embed(q[5]) << 16),
        embed(q[6]) | (embed(q[7]) << 16)
    );
}

int main() {
    constexpr int N = 65536;

    std::vector<uint32_t> hx(N);
    std::vector<uint4> hy(N);

    for (uint32_t i = 0; i < N; ++i)
        hx[i] = i | ((i ^ 0xa5a5u) << 16);

    uint32_t *dx;
    uint4 *dy;

    CHECK(cudaMalloc(&dx, N*sizeof(uint32_t)));
    CHECK(cudaMalloc(&dy, N*sizeof(uint4)));

    CHECK(cudaMemcpy(
        dx, hx.data(), N*sizeof(uint32_t),
        cudaMemcpyHostToDevice
    ));

    for (int mode = 0; mode < 2; ++mode) {
        if (mode == 0)
            kernel_or<<<N/256,256>>>(dx,dy,N);
        else
            kernel_xor<<<N/256,256>>>(dx,dy,N);

        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());

        CHECK(cudaMemcpy(
            hy.data(), dy, N*sizeof(uint4),
            cudaMemcpyDeviceToHost
        ));

        for (int i = 0; i < N; ++i) {
            uint4 a = hy[i];
            uint4 b = reference(hx[i]);

            if (a.x != b.x || a.y != b.y ||
                a.z != b.z || a.w != b.w) {
                printf("FAIL mode=%d i=%d\n",mode,i);
                return 1;
            }
        }

        printf("%s: %d/%d PASS\n",
            mode ? "XOR" : "OR", N, N);
    }

    CHECK(cudaFree(dx));
    CHECK(cudaFree(dy));
    return 0;
}
