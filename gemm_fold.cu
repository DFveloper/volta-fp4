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


// E4M3 scale * 128, broadcast into half2.
__device__ __forceinline__
uint32_t fold_scale(uint8_t x) {
    uint16_t h = __half_as_ushort(
        __float2half_rn(
            scale_embed(x) * 0x1p15f
        )
    );

    return uint32_t(h) | (uint32_t(h) << 16);
}

__device__ __forceinline__
uint32_t mul_half2(uint32_t x, uint32_t y) {
    uint32_t r;

    asm(
        "mul.rn.f16x2 %0, %1, %2;"
        : "=r"(r)
        : "r"(x), "r"(y)
    );

    return r;
}

__device__ __forceinline__
uint4 fold_frag(uint4 r, uint32_t s) {
    return make_uint4(
        mul_half2(r.x, s),
        mul_half2(r.y, s),
        mul_half2(r.z, s),
        mul_half2(r.w, s)
    );
}

// Exhaustively check all finite positive scales
// and all 16 E2M1 encodings on GPU.
__global__
void fold_verify_kernel(float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= 16 * 127)
        return;

    uint32_t q = i / 127;
    uint32_t s = i % 127;

    uint32_t h =
        ((q & 8u) << 12) |
        ((q & 7u) << 9);

    uint32_t pair = h | (h << 16);

    uint32_t r = mul_half2(
        pair, fold_scale(s)
    );

    out[i] = __half2float(
        __ushort_as_half(uint16_t(r))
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


        uint32_t sa = fold_scale(Sa[b * M + mr]);
        uint32_t sb = fold_scale(Sb[b * N + nr]);

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int kw = b * 2 + h;

            uint4 a = fold_frag(
                load_frag<MODE>(
                    A, Ae, kw * M + mr
                ), sa
            );

            uint4 w = fold_frag(
                load_frag<MODE>(
                    B, Be, kw * N + nr
                ), sb
            );

            mma884(
                acc,
                a.x, a.y,
                w.x, w.y
            );

            mma884(
                acc,
                a.z, a.w,
                w.z, w.w
            );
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
            acc[j] * (global_scale * 0x1p14f);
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


double cpu_ref(
    const Matrix& A,
    const Matrix& B,
    int m, int n,
    float global_scale,
    double& abs_sum
) {
    double acc = 0;
    abs_sum = 0;

    for (int b = 0; b < A.K/16; ++b) {

        double sa = scale_ref(
            A.scales[b*A.rows+m]
        );

        double sb = scale_ref(
            B.scales[b*B.rows+n]
        );

        for (int k = 0; k < 16; ++k) {
            int kk = b*16 + k;

            double term =
                qint(A.q[size_t(m)*A.K+kk]) *
                qint(B.q[size_t(n)*B.K+kk]) *
                0.25 * sa * sb * global_scale;

            acc += term;
            abs_sum += std::fabs(term);
        }
    }

    return acc;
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


    {
        float* dtest;
        constexpr int count = 16 * 127;

        CUDA(cudaMalloc(
            &dtest, count * sizeof(float)
        ));

        fold_verify_kernel
            <<<(count + 127) / 128, 128>>>(dtest);

        std::vector<float> htest(count);

        CUDA(cudaMemcpy(
            htest.data(), dtest,
            count * sizeof(float),
            cudaMemcpyDeviceToHost
        ));

        for (int i = 0; i < count; ++i) {
            float ref =
                qint(i / 127) * 0.5f *
                scale_ref(i % 127) / 128.0f;

            if (htest[i] != ref) {
                fprintf(stderr,
                    "Scale folding FAIL "
                    "q=%d scale=%d GPU=%g CPU=%g\n",
                    i / 127, i % 127,
                    htest[i], ref
                );

                return 7;
            }
        }

        CUDA(cudaFree(dtest));

        printf(
            "Scale folding: PASS "
            "(2032/2032 exact)\n"
        );
    }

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
    double max_error = 0;
    double max_normalized_error = 0;
    double sum_error2 = 0;
    double sum_ref2 = 0;

    for (size_t i = 0; i < checks; ++i) {

        size_t ix = count <= checks
                  ? i : size_t(rng()) % count;

        int m = ix / N;
        int n = ix % N;

        double abs_sum;
        double ref = cpu_ref(A, B, m, n, G, abs_sum);
        double err = std::fabs(c4[ix] - ref);

        double normalized =
            err / std::max(1.0, abs_sum);

        max_normalized_error = std::max(
            max_normalized_error, normalized
        );

        sum_error2 += err * err;
        sum_ref2 += ref * ref;

        max_error = std::max(max_error, err);

        if (normalized > 2e-4) {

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
    printf("Max normalized error: %.9g\n",
           max_normalized_error);
    printf("Relative L2 error: %.9g\n",
           std::sqrt(
               sum_error2 / std::max(1.0, sum_ref2)
           ));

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
