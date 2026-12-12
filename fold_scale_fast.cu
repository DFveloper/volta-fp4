#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

__device__ __forceinline__
uint32_t fold_old(uint8_t code) {
    float f = __half2float(
        __ushort_as_half(uint16_t(code) << 7)
    );
    uint32_t h = __half_as_ushort(
        __float2half_rn(f * 0x1p15f)
    );
    return h | (h << 16);
}

__device__ __forceinline__
uint32_t fold_half2(uint8_t code) {
    uint32_t x = uint32_t(code) * 0x00800080u;
    uint32_t r;

    asm("mul.rn.f16x2 %0, %1, %2;"
        : "=r"(r)
        : "r"(x), "r"(0x78007800u));

    return r;
}

__device__ __forceinline__
uint32_t fold_int(uint8_t code) {
    if (code < 8) {
        return __byte_perm(
            0x3a383400u,
            0x3f3e3d3cu,
            uint32_t(code) * 0x1010u
        );
    }

    return uint32_t(code) * 0x00800080u
         + 0x3c003c00u;
}

#define KERNEL(name, func) \
extern "C" __global__ \
void name(const uint8_t *x, uint32_t *y) { \
    int i = threadIdx.x; \
    y[i] = func(x[i]); \
}

KERNEL(kernel_old, fold_old)
KERNEL(kernel_half2, fold_half2)
KERNEL(kernel_int, fold_int)

int main() {
    constexpr int N = 128;

    uint8_t hx[N];
    uint32_t ref[N], half2[N], integer[N];

    for (int i = 0; i < N; ++i)
        hx[i] = i;

    uint8_t *dx;
    uint32_t *dy;

    CHECK(cudaMalloc(&dx, sizeof(hx)));
    CHECK(cudaMalloc(&dy, sizeof(ref)));
    CHECK(cudaMemcpy(dx, hx, sizeof(hx),
                     cudaMemcpyHostToDevice));

    kernel_old<<<1,N>>>(dx,dy);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(ref,dy,sizeof(ref),
                     cudaMemcpyDeviceToHost));

    kernel_half2<<<1,N>>>(dx,dy);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(half2,dy,sizeof(half2),
                     cudaMemcpyDeviceToHost));

    kernel_int<<<1,N>>>(dx,dy);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(integer,dy,sizeof(integer),
                     cudaMemcpyDeviceToHost));

    int err_h = 0, err_i = 0;

    for (int i = 0; i < N; ++i) {
        if (ref[i] != half2[i]) {
            printf("HALF2 FAIL %d: %08x != %08x\n",
                   i,ref[i],half2[i]);
            ++err_h;
        }

        if (ref[i] != integer[i]) {
            printf("INT FAIL %d: %08x != %08x\n",
                   i,ref[i],integer[i]);
            ++err_i;
        }
    }

    printf("HALF2: %d/%d PASS\n",N-err_h,N);
    printf("INT:   %d/%d PASS\n",N-err_i,N);

    CHECK(cudaFree(dx));
    CHECK(cudaFree(dy));

    return err_h || err_i;
}
