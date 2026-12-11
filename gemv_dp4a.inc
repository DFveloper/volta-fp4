
#ifndef GEMV_THREADS
#define GEMV_THREADS 128
#endif

#ifndef GEMV_UNROLL
#define GEMV_UNROLL 4
#endif

__device__ __forceinline__
uint32_t fp4_to_i8x4(uint32_t x) {

    uint32_t sel =
          ((x >> 1)  & 0x0007u)
        | ((x >> 5)  & 0x0070u)
        | ((x >> 9)  & 0x0700u)
        | ((x >> 13) & 0x7000u);

    uint32_t mag = __byte_perm(
        0x03020100u,
        0x0c080604u,
        sel
    );

    uint32_t sign =
        ((x >> 7) & 0x01010101u) * 255u;

    return __vsub4(mag ^ sign, sign);
}

__device__ __forceinline__
int dot_fp4x8(
    uint32_t a,
    uint32_t b,
    int acc
) {
    acc = __dp4a(
        int(fp4_to_i8x4(a)),
        int(fp4_to_i8x4(b)),
        acc
    );

    return __dp4a(
        int(fp4_to_i8x4(__brev(a))),
        int(fp4_to_i8x4(__brev(b))),
        acc
    );
}

__global__
void gemv_dp4a(
    const uint32_t* __restrict__ A,
    const uint32_t* __restrict__ B,
    const uint8_t* __restrict__ Sa,
    const uint8_t* __restrict__ Sb,
    float* __restrict__ C,
    int N,
    int K,
    float global_scale
) {
    const int n =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (n >= N) return;

    const int z = blockIdx.z;
    const int splits = gridDim.z;

    const int blocks = K / 16;

    const int begin = blocks*z/splits;
    const int end = blocks*(z+1)/splits;

    float acc = 0.0f;

    DO_PRAGMA(unroll GEMV_UNROLL)
    for (int kb = begin; kb < end; ++kb) {

        const uint32_t a0 = A[kb*2];
        const uint32_t a1 = A[kb*2+1];

        const uint32_t b0 =
            B[size_t(kb*2)*N+n];

        const uint32_t b1 =
            B[size_t(kb*2+1)*N+n];

        int dot = dot_fp4x8(a0,b0,0);
        dot = dot_fp4x8(a1,b1,dot);

        const float sa = scale_embed(Sa[kb]);

        const float sb =
            scale_embed(Sb[size_t(kb)*N+n]);

        acc = fmaf(float(dot),sa*sb,acc);
    }

    C[size_t(z)*N+n] =
        acc * (global_scale * 0x1p14f);
}

