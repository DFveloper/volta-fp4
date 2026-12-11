
#ifndef BLOCKS_PER_SM
#define BLOCKS_PER_SM 8
#endif

#ifndef MMA_REUSE
#define MMA_REUSE 16
#endif

#ifndef ACC_CHAINS
#define ACC_CHAINS 4
#endif

#ifndef BENCH_THREADS
#define BENCH_THREADS 128
#endif

#ifndef OUTER_UNROLL
#define OUTER_UNROLL 4
#endif

#define STR_IMPL(x) #x
#define STR(x) STR_IMPL(x)
#define DO_PRAGMA(x) _Pragma(STR(x))

static_assert(ACC_CHAINS >= 2);
static_assert(ACC_CHAINS % 2 == 0);
static_assert(MMA_REUSE % (ACC_CHAINS / 2) == 0);

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <cmath>

#define CUDA(x) do {                                      \
    cudaError_t e = (x);                                   \
    if (e != cudaSuccess) {                                \
        fprintf(stderr, "%s:%d: %s\n",                     \
                __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(1);                                          \
    }                                                     \
} while (0)

constexpr int THREADS = BENCH_THREADS;
constexpr int STEPS = 32;
constexpr int REPEAT = 20;
constexpr uint32_t MASK = 0x8E008E00u;

enum Mode {
    NIBBLE_SWAR = 0,
    BREV_SHF = 1,
    BREV_PRMT = 2,
    BREV_PRMT2 = 3,
    FP16_PREEXPANDED = 4
};

const char *names[] = {
    "NIBBLE_SWAR",
    "BREV_SHF",
    "BREV_PRMT",
    "BREV_PRMT2",
    "FP16_PREEXPANDED"
};

// -------------------------------------------------------
// FP4 encoding and CPU reference
// -------------------------------------------------------

uint16_t embed(uint8_t q) {
    return ((q & 8u) << 12) | ((q & 7u) << 9);
}

uint8_t reverse8(uint8_t x) {
    x = ((x & 0x55) << 1) | ((x >> 1) & 0x55);
    x = ((x & 0x33) << 2) | ((x >> 2) & 0x33);
    return (x << 4) | (x >> 4);
}

uint8_t enc(uint8_t q) {
    return embed(q) >> 8;
}

uint32_t pack_brev(const uint8_t *q) {
    uint32_t b0 = enc(q[2]) | reverse8(enc(q[5]));
    uint32_t b1 = enc(q[0]) | reverse8(enc(q[7]));
    uint32_t b2 = enc(q[3]) | reverse8(enc(q[4]));
    uint32_t b3 = enc(q[1]) | reverse8(enc(q[6]));

    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

uint32_t pack_nibble(const uint8_t *q) {
    const int order[8] = {6, 4, 2, 0, 7, 5, 3, 1};
    uint32_t x = 0;

    for (int i = 0; i < 8; ++i)
        x |= uint32_t(q[order[i]]) << (4 * i);

    return x;
}

uint32_t pair_ref(uint8_t a, uint8_t b) {
    return uint32_t(embed(a)) |
          (uint32_t(embed(b)) << 16);
}

// -------------------------------------------------------
// GPU conversion paths
// -------------------------------------------------------

__device__ __forceinline__
uint32_t nibble_pair(uint32_t x) {
    return (x & 0x80008000u) |
           ((x >> 3) & 0x0E000E00u);
}

template<int MODE>
__device__ __forceinline__
uint4 decode(uint32_t x) {
    uint4 r;

    if constexpr (MODE == NIBBLE_SWAR) {
        r.x = nibble_pair(x);
        r.y = nibble_pair(x << 4);
        r.z = nibble_pair(x << 8);
        r.w = nibble_pair(x << 12);
    } else {
        uint32_t rev = __brev(x);

        r.x = x & MASK;
        r.z = rev & MASK;

        if constexpr (MODE == BREV_SHF) {
            r.y = (x << 8) & MASK;
            r.w = (rev << 8) & MASK;
        }

        if constexpr (MODE == BREV_PRMT) {
            r.y = __byte_perm(x, 0u, 0x2404) & MASK;
            r.w = (rev << 8) & MASK;
        }

        if constexpr (MODE == BREV_PRMT2) {
            r.y = __byte_perm(x, 0u, 0x2404) & MASK;
            r.w = __byte_perm(rev, 0u, 0x2404) & MASK;
        }
    }

    return r;
}

template<int MODE>
__device__ __forceinline__
uint4 load_frag(
    const uint32_t *__restrict__ packed,
    const uint4 *__restrict__ expanded,
    int i
) {
    if constexpr (MODE == FP16_PREEXPANDED)
        return expanded[i];
    else
        return decode<MODE>(packed[i]);
}

// -------------------------------------------------------
// Native Volta Tensor Core instruction
// -------------------------------------------------------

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
        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]), "+f"(c[1]),
          "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]),
          "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
    );
}

// -------------------------------------------------------
// Exact bitwise correctness
// -------------------------------------------------------

template<int MODE>
__global__
void verify_kernel(
    const uint32_t *packed,
    const uint4 *expanded,
    uint4 *out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = load_frag<MODE>(packed, expanded, i);
}

// -------------------------------------------------------
// Subnormal HMMA correctness
// -------------------------------------------------------

template<bool W4A4>
__global__
void smoke_kernel(uint32_t packed, float *out) {
    uint4 r = decode<BREV_SHF>(packed);

    // FP16 1.0, or embedded FP4 0.5.
    constexpr uint32_t a =
        W4A4 ? 0x02000200u : 0x3C003C00u;

    float c0[8] = {};
    float c1[8] = {};

    mma884(c0, a, a, r.x, r.y);
    mma884(c1, a, a, r.z, r.w);

    constexpr float scale =
        W4A4 ? 268435456.0f : 16384.0f;

    int tid = threadIdx.x;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out[tid * 16 + j] = c0[j] * scale;
        out[tid * 16 + 8 + j] = c1[j] * scale;
    }
}

// -------------------------------------------------------
// Conversion-only throughput
// Four independent checksum accumulators.
// -------------------------------------------------------

template<int MODE>
__global__
void unpack_kernel(
    const uint32_t *__restrict__ packed,
    const uint4 *__restrict__ expanded,
    uint4 *__restrict__ out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    uint4 acc = make_uint4(0, 0, 0, 0);

    #pragma unroll 4
    for (int i = 0; i < STEPS; ++i) {
        uint4 r = load_frag<MODE>(
            packed, expanded, tid + i * stride);

        acc.x += r.x;
        acc.y += r.y;
        acc.z += r.z;
        acc.w += r.w;
    }

    out[tid] = acc;
}

// -------------------------------------------------------
// Fused FP4 -> register -> HMMA
// No intermediate shared/global FP16 buffer.
// -------------------------------------------------------


template<int MODE>
__global__
void fused_kernel(
    const uint32_t *__restrict__ packed,
    const uint4 *__restrict__ expanded,
    float2 *__restrict__ out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    constexpr uint32_t a = 0x3C003C00u;
    constexpr int GROUPS = MMA_REUSE / (ACC_CHAINS / 2);

    // Independent accumulator chains
    float c[ACC_CHAINS][8] = {};

    DO_PRAGMA(unroll OUTER_UNROLL)
    for (int i = 0; i < STEPS; ++i) {
        uint4 r = load_frag<MODE>(
            packed, expanded, tid + i * stride
        );

        #pragma unroll
        for (int g = 0; g < GROUPS; ++g) {

            #pragma unroll
            for (int j = 0; j < ACC_CHAINS; j += 2) {
                mma884(c[j], a, a, r.x, r.y);
                mma884(c[j + 1], a, a, r.z, r.w);
            }
        }
    }

    float s0 = 0.0f;
    float s1 = 0.0f;

    #pragma unroll
    for (int j = 0; j < ACC_CHAINS; j += 2) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            s0 += c[j][k];
            s1 += c[j + 1][k];
        }
    }

    out[tid] = make_float2(
        s0 * 16384.0f,
        s1 * 16384.0f
    );
}

// -------------------------------------------------------
// Timing
// -------------------------------------------------------

template<class F>
float time_ms(F launch) {
    cudaEvent_t begin, end;
    CUDA(cudaEventCreate(&begin));
    CUDA(cudaEventCreate(&end));

    for (int i = 0; i < 5; ++i)
        launch();

    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());

    CUDA(cudaEventRecord(begin));

    for (int i = 0; i < REPEAT; ++i)
        launch();

    CUDA(cudaEventRecord(end));
    CUDA(cudaEventSynchronize(end));
    CUDA(cudaGetLastError());

    float ms;
    CUDA(cudaEventElapsedTime(&ms, begin, end));

    CUDA(cudaEventDestroy(begin));
    CUDA(cudaEventDestroy(end));

    return ms / REPEAT;
}

// -------------------------------------------------------
// Per-mode benchmark
// -------------------------------------------------------

template<int MODE>
void run(
    const uint32_t *packed,
    const uint4 *expanded,
    const std::vector<uint4>& reference,
    uint4 *verify,
    uint4 *uout,
    float2 *mout,
    int blocks,
    std::vector<float2>& mma_ref
) {
    const int n = reference.size();
    const int nthreads = blocks * THREADS;

    verify_kernel<MODE>
        <<<(n + 255) / 256, 256>>>(
            packed, expanded, verify, n);

    CUDA(cudaGetLastError());

    std::vector<uint4> result(n);

    CUDA(cudaMemcpy(
        result.data(), verify,
        n * sizeof(uint4),
        cudaMemcpyDeviceToHost));

    if (memcmp(result.data(), reference.data(),
               n * sizeof(uint4)) != 0) {
        fprintf(stderr, "%s: bitwise FAIL\n", names[MODE]);
        exit(2);
    }

    float unpack_ms = time_ms([&]() {
        unpack_kernel<MODE><<<blocks, THREADS>>>(
            packed, expanded, uout);
    });

    float fused_ms = time_ms([&]() {
        fused_kernel<MODE><<<blocks, THREADS>>>(
            packed, expanded, mout);
    });

    std::vector<float2> m(nthreads);

    CUDA(cudaMemcpy(
        m.data(), mout,
        nthreads * sizeof(float2),
        cudaMemcpyDeviceToHost));

    for (const auto &v : m) {
        if (!std::isfinite(v.x) || !std::isfinite(v.y)) {
            fprintf(stderr, "%s: nonfinite MMA\n",
                    names[MODE]);
            exit(3);
        }
    }

    if (mma_ref.empty()) {
        mma_ref = m;
    } else if (memcmp(
        m.data(), mma_ref.data(),
        nthreads * sizeof(float2)) != 0) {
        fprintf(stderr, "%s: MMA mismatch\n", names[MODE]);
        exit(4);
    }

    double bytes = double(n) *
        (MODE == FP16_PREEXPANDED ? 16 : 4);

    // m8n8k4 computes four independent matrices per warp.
    // Two MMA instructions per input word per thread.
    double flops =
        double(n) / 32.0 * 2.0 * 4.0 *
        8.0 * 8.0 * 4.0 * 2.0 * MMA_REUSE;

    printf(
        "%-20s PASS | "
        "unpack %8.4f ms | %8.2f GB/s | "
        "%8.2f Gval/s | "
        "fused %8.4f ms | %7.3f TFLOP/s\n",
        names[MODE],
        unpack_ms,
        bytes / (unpack_ms * 1e6),
        double(n) * 8.0 / (unpack_ms * 1e6),
        fused_ms,
        flops / (fused_ms * 1e9)
    );
}

// -------------------------------------------------------
// Main
// -------------------------------------------------------

int main() {
    CUDA(cudaSetDevice(0));

    cudaDeviceProp p;
    CUDA(cudaGetDeviceProperties(&p, 0));

    printf("GPU: %s, SM %d.%d, %d SMs\n",
           p.name, p.major, p.minor,
           p.multiProcessorCount);

    if (p.major != 7 || p.minor != 0) {
        fprintf(stderr, "This experiment targets SM70.\n");
        return 1;
    }

    const int blocks = p.multiProcessorCount * BLOCKS_PER_SM;
    const int nthreads = blocks * THREADS;
    const int n = nthreads * STEPS;

    printf("Words: %d, FP4 values: %d\n", n, n * 8);
    printf("Packed input: %.2f MiB\n",
           n * 4.0 / 1048576.0);
    printf("FP16 input: %.2f MiB\n\n",
           n * 16.0 / 1048576.0);

    std::mt19937 rng(42);

    std::vector<uint32_t> hn(n), hb(n);
    std::vector<uint4> hr(n);

    for (int i = 0; i < n; ++i) {
        uint8_t q[8];

        for (int j = 0; j < 8; ++j)
            q[j] = rng() & 15;

        // Exhaustively cover all 16x16 code pairs.
        if (i < 256) {
            for (int j = 0; j < 8; ++j)
                q[j] = (j & 1) ? (i >> 4) : (i & 15);
        }

        hn[i] = pack_nibble(q);
        hb[i] = pack_brev(q);

        hr[i] = make_uint4(
            pair_ref(q[0], q[1]),
            pair_ref(q[2], q[3]),
            pair_ref(q[4], q[5]),
            pair_ref(q[6], q[7])
        );
    }

    uint32_t *dn, *db;
    uint4 *de, *dv, *du;
    float2 *dm;
    float *ds;

    CUDA(cudaMalloc(&dn, n * sizeof(uint32_t)));
    CUDA(cudaMalloc(&db, n * sizeof(uint32_t)));
    CUDA(cudaMalloc(&de, n * sizeof(uint4)));
    CUDA(cudaMalloc(&dv, n * sizeof(uint4)));
    CUDA(cudaMalloc(&du, nthreads * sizeof(uint4)));
    CUDA(cudaMalloc(&dm, nthreads * sizeof(float2)));
    CUDA(cudaMalloc(&ds, 32 * 16 * sizeof(float)));

    CUDA(cudaMemcpy(dn, hn.data(), n * sizeof(uint32_t),
                    cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(db, hb.data(), n * sizeof(uint32_t),
                    cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(de, hr.data(), n * sizeof(uint4),
                    cudaMemcpyHostToDevice));

    // A=1, B=[0.5,1,1.5,2,-0.5,-1,3,6].
    // Expected two dot products: 5 and 7.5.
    const uint8_t sq[8] = {1, 2, 3, 4, 9, 10, 5, 7};

    float hs[32 * 16];

    smoke_kernel<false><<<1, 32>>>(pack_brev(sq), ds);

    CUDA(cudaMemcpy(hs, ds, sizeof(hs),
                    cudaMemcpyDeviceToHost));

    for (int i = 0; i < 32 * 16; ++i) {
        float expected = (i % 16 < 8) ? 5.0f : 7.5f;

        if (hs[i] != expected) {
            fprintf(stderr,
                "W4A16 smoke FAIL: %f expected %f\n",
                hs[i], expected);
            return 5;
        }
    }

    printf("W4A16 subnormal HMMA: PASS\n");

    smoke_kernel<true><<<1, 32>>>(pack_brev(sq), ds);

    CUDA(cudaMemcpy(hs, ds, sizeof(hs),
                    cudaMemcpyDeviceToHost));

    for (int i = 0; i < 32 * 16; ++i) {
        float expected = (i % 16 < 8) ? 2.5f : 3.75f;

        if (hs[i] != expected) {
            fprintf(stderr,
                "W4A4 smoke FAIL: %f expected %f\n",
                hs[i], expected);
            return 6;
        }
    }

    printf("W4A4 subnormal HMMA: PASS\n\n");

    std::vector<float2> mma_ref;

    run<NIBBLE_SWAR>(
        dn, de, hr, dv, du, dm, blocks, mma_ref);

    run<BREV_SHF>(
        db, de, hr, dv, du, dm, blocks, mma_ref);

    run<BREV_PRMT>(
        db, de, hr, dv, du, dm, blocks, mma_ref);

    run<BREV_PRMT2>(
        db, de, hr, dv, du, dm, blocks, mma_ref);

    run<FP16_PREEXPANDED>(
        nullptr, de, hr, dv, du, dm, blocks, mma_ref);

    CUDA(cudaFree(dn));
    CUDA(cudaFree(db));
    CUDA(cudaFree(de));
    CUDA(cudaFree(dv));
    CUDA(cudaFree(du));
    CUDA(cudaFree(dm));
    CUDA(cudaFree(ds));

    return 0;
}
