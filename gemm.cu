#define main old_bench_main
#include "bench.cu"
#undef main

#include <algorithm>

constexpr int GEMM_THREADS = 256;

// Positive finite E4M3FN -> actual scale
float scale_ref(uint8_t x) {
    int e = (x >> 3) & 15;
    int m = x & 7;

    return std::ldexp(
        float(e ? 8 + m : m),
        e ? e - 10 : -9
    );
}

// Returns actual E4M3 scale * 2^-8
__device__ __forceinline__
float scale_embed(uint8_t x) {
    return __half2float(
        __ushort_as_half(uint16_t(x & 127) << 7)
    );
}

__device__ __forceinline__
int source_lane(int group, int idx) {
    return group * 4 + (idx & 3)
         + ((idx & 4) ? 16 : 0);
}

// A: M x K
// B: N x K (transposed logical weight)
// C: M x N
//
// Packed layout: [K/8][rows]
// Scale layout:  [K/16][rows]

template<int MODE>
__global__
void gemm_w4a4(
    const uint32_t *__restrict__ A,
    const uint32_t *__restrict__ B,
    const uint4 *__restrict__ Ae,
    const uint4 *__restrict__ Be,
    const uint8_t *__restrict__ Sa,
    const uint8_t *__restrict__ Sb,
    float *__restrict__ C,
    int M, int N, int K,
    float global_scale
) {
    int tid = blockIdx.x * blockDim.x
            + threadIdx.x;

    int warp = tid >> 5;
    int lane = tid & 31;

    int nt = N / 32;

    if (warp >= (M / 8) * nt)
        return;

    int m0 = (warp / nt) * 8;
    int n0 = (warp % nt) * 32;

    int group = (lane >> 2) & 3;

    int idx = (lane & 3)
            + ((lane & 16) ? 4 : 0);

    int mr = m0 + idx;
    int nr = n0 + group * 8 + idx;

    float acc[8] = {};

    for (int b = 0; b < K / 16; ++b) {

        float tmp[8] = {};

        float sa = scale_embed(Sa[b * M + mr]);
        float sb = scale_embed(Sb[b * N + nr]);

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int kw = b * 2 + h;

            uint4 a = load_frag<MODE>(
                A, Ae, kw * M + mr
            );

            uint4 w = load_frag<MODE>(
                B, Be, kw * N + nr
            );

            mma884(
                tmp,
                a.x, a.y,
                w.x, w.y
            );

            mma884(
                tmp,
                a.z, a.w,
                w.z, w.w
            );
        }

        // Two distinct output rows per lane
        int rr = (lane & 1)
               + ((lane & 16) ? 4 : 0);

        float ar0 = __shfl_sync(
            0xffffffffu, sa,
            source_lane(group, rr)
        );

        float ar1 = __shfl_sync(
            0xffffffffu, sa,
            source_lane(group, rr + 2)
        );

        // Four distinct output columns per lane
        int cc = lane & 2;

        float bc[4];

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = cc + (j & 1)
                         + ((j & 2) ? 4 : 0);

            bc[j] = __shfl_sync(
                0xffffffffu, sb,
                source_lane(group, col)
            );
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {

            float as = (j & 2) ? ar1 : ar0;

            int bs_idx = (j & 1)
                       | ((j & 4) >> 1);

            float bs = bc[bs_idx];

            float s = as * bs * 0x1p44f;

            acc[j] = fmaf(tmp[j], s, acc[j]);
        }
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {

        int row = m0
                + (lane & 1)
                + (j & 2)
                + ((lane & 16) ? 4 : 0);

        int col = n0 + group * 8
                + (lane & 2)
                + (j & 1)
                + (j & 4);

        C[row * N + col] =
            acc[j] * global_scale;
    }
}

// -------------------------------------------------------
// Test data
// -------------------------------------------------------

struct Matrix {
    int rows, K;

    std::vector<uint8_t> q, scales;
    std::vector<uint32_t> packed;
    std::vector<uint4> expanded;

    Matrix(int r, int k, std::mt19937& rng)
        : rows(r), K(k),
          q(size_t(r)*k),
          scales(size_t(r)*k/16),
          packed(size_t(r)*k/8),
          expanded(size_t(r)*k/8)
    {
        for (auto& x : q)
            x = rng() & 15;

        // All positive finite E4M3FN bit patterns
        for (auto& x : scales)
            x = rng() % 127;

        for (int kw = 0; kw < K/8; ++kw) {
            for (int i = 0; i < rows; ++i) {
                const uint8_t* p =
                    &q[size_t(i)*K + kw*8];

                size_t ix = size_t(kw)*rows+i;

                packed[ix] = pack_brev(p);

                expanded[ix] = make_uint4(
                    pair_ref(p[0], p[1]),
                    pair_ref(p[2], p[3]),
                    pair_ref(p[4], p[5]),
                    pair_ref(p[6], p[7])
                );
            }
        }
    }
};

template<class T>
T* upload(const std::vector<T>& v) {
    T* p;

    CUDA(cudaMalloc(
        &p, v.size()*sizeof(T)
    ));

    CUDA(cudaMemcpy(
        p, v.data(), v.size()*sizeof(T),
        cudaMemcpyHostToDevice
    ));

    return p;
}

// Exact E2M1 values multiplied by 2
int qint(uint8_t x) {
    constexpr int table[8] = {
        0, 1, 2, 3, 4, 6, 8, 12
    };

    int v = table[x & 7];

    return (x & 8) ? -v : v;
}

float cpu_ref(
    const Matrix& A,
    const Matrix& B,
    int m, int n,
    float global_scale
) {
    float acc = 0;

    for (int b = 0; b < A.K/16; ++b) {

        int dot = 0;

        for (int k = 0; k < 16; ++k) {
            int kk = b*16 + k;

            dot += qint(A.q[size_t(m)*A.K+kk])
                 * qint(B.q[size_t(n)*B.K+kk]);
        }

        float sa = scale_ref(
            A.scales[b*A.rows+m]
        );

        float sb = scale_ref(
            B.scales[b*B.rows+n]
        );

        acc = std::fma(
            float(dot)*0.25f, sa*sb, acc
        );
    }

    return acc * global_scale;
}

// -------------------------------------------------------
// Main
// -------------------------------------------------------

int main(int argc, char** argv) {

    int M = argc > 1 ? atoi(argv[1]) : 128;
    int N = argc > 2 ? atoi(argv[2]) : 2048;
    int K = argc > 3 ? atoi(argv[3]) : 2048;

    if (M <= 0 || N <= 0 || K <= 0 ||
        M%8 || N%32 || K%16) {
        fprintf(stderr,
            "Required: M%%8=N%%32=K%%16=0\n");
        return 1;
    }

    CUDA(cudaSetDevice(0));

    std::mt19937 rng(42);

    Matrix A(M, K, rng);
    Matrix B(N, K, rng);

    auto da = upload(A.packed);
    auto db = upload(B.packed);

    auto dae = upload(A.expanded);
    auto dbe = upload(B.expanded);

    auto sa = upload(A.scales);
    auto sb = upload(B.scales);

    float* dc;

    size_t count = size_t(M)*N;

    CUDA(cudaMalloc(
        &dc, count*sizeof(float)
    ));

    int warps = (M/8)*(N/32);
    int blocks = (warps*32 + GEMM_THREADS-1)
               / GEMM_THREADS;

    // Non-unit global scales:
    // g_A = 0.125, g_B = 0.25
    constexpr float G = 0.03125f;

    auto launch_fp4 = [&]() {
        gemm_w4a4<BREV_PRMT>
            <<<blocks, GEMM_THREADS>>>(
                da, db, dae, dbe,
                sa, sb, dc, M, N, K, G
            );
    };

    auto launch_fp16 = [&]() {
        gemm_w4a4<FP16_PREEXPANDED>
            <<<blocks, GEMM_THREADS>>>(
                da, db, dae, dbe,
                sa, sb, dc, M, N, K, G
            );
    };

    float t4 = time_ms(launch_fp4);

    std::vector<float> c4(count);

    CUDA(cudaMemcpy(
        c4.data(), dc, count*sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    float t16 = time_ms(launch_fp16);

    std::vector<float> c16(count);

    CUDA(cudaMemcpy(
        c16.data(), dc, count*sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    // Compare all outputs against expanded baseline.
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(c4[i]) ||
            c4[i] != c16[i]) {

            fprintf(stderr,
                "FP16 baseline mismatch at %zu\n",
                i);

            return 2;
        }
    }

    // Exhaustive CPU check for small matrices;
    // sampled check for large matrices.
    size_t checks = std::min(count, size_t(1024));
    float max_error = 0;

    for (size_t i = 0; i < checks; ++i) {

        size_t ix = count <= checks
                  ? i : size_t(rng()) % count;

        int m = ix / N;
        int n = ix % N;

        float ref = cpu_ref(A, B, m, n, G);
        float err = std::fabs(c4[ix] - ref);

        max_error = std::max(max_error, err);

        if (err > 1e-5f *
                  std::max(1.0f, std::fabs(ref))) {

            fprintf(stderr,
                "CPU mismatch (%d,%d): "
                "GPU=%g CPU=%g ERR=%g\n",
                m, n, c4[ix], ref, err);

            return 3;
        }
    }

    double flops = 2.0*M*N*K;

    printf("M=%d N=%d K=%d\n", M,N,K);
    printf("FP16 comparison: PASS\n");
    printf("CPU reference: PASS (%zu outputs)\n",
           checks);
    printf("Max absolute error: %g\n", max_error);

    printf("NVFP4: %8.4f ms | %8.3f TFLOPS\n",
           t4, flops/(t4*1e9));

    printf("FP16 : %8.4f ms | %8.3f TFLOPS\n",
           t16, flops/(t16*1e9));

    printf("Speedup: %.4fx\n", t16/t4);

    CUDA(cudaFree(da));
    CUDA(cudaFree(db));
    CUDA(cudaFree(dae));
    CUDA(cudaFree(dbe));
    CUDA(cudaFree(sa));
    CUDA(cudaFree(sb));
    CUDA(cudaFree(dc));

    return 0;
}
