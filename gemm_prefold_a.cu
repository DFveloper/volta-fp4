#include <cstring>

#ifndef GROUP_M
#define GROUP_M 4
#endif

#ifndef MIN_BLOCKS
#define MIN_BLOCKS 0
#endif

static_assert(GROUP_M > 0);


#include <type_traits>

#ifndef PIPE_BUFFERS
#define PIPE_BUFFERS 1
#endif

static_assert(
    PIPE_BUFFERS == 1 || PIPE_BUFFERS == 2
);

#define main old_bench_main
#include "bench.cu"
#undef main

#include <algorithm>


#ifndef BM
#define BM 32
#endif

#ifndef BN
#define BN 64
#endif

#ifndef BK
#define BK 64
#endif

#ifndef K_UNROLL
#define K_UNROLL 2
#endif

#define STR_IMPL(x) #x
#define STR(x) STR_IMPL(x)
#define DO_PRAGMA(x) _Pragma(STR(x))

static_assert(BM % 8 == 0);
static_assert(BN % 32 == 0);
static_assert(BK % 16 == 0);


#ifndef WM
#define WM 2
#endif

#ifndef WN
#define WN 2
#endif

constexpr int WARP_M = WM * 8;
constexpr int WARP_N = WN * 32;

static_assert(BM % WARP_M == 0);
static_assert(BN % WARP_N == 0);

constexpr int GEMM_THREADS =
    (BM / WARP_M) *
    (BN / WARP_N) * 32;


static_assert(GEMM_THREADS <= 1024);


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


// Cooperative load, decode and scale folding.
//
// Shared memory layout:
// [K/8][fragment component][row]
//
// Every scale is loaded once for 16 FP4 values.

template<int MODE, int ROWS>
__device__ __forceinline__
void stage_tile(
    const uint32_t* packed,
    const uint4* expanded,
    const uint8_t* scales,
    uint32_t tile[BK/8][4][ROWS],
    int row0,
    int k0,
    int rows,
    int K
) {
    for (int i = threadIdx.x;
         i < (BK/16)*ROWS;
         i += blockDim.x) {

        int row = i % ROWS;
        int kb  = i / ROWS;

        int gr = row0 + row;
        int gb = k0/16 + kb;

        bool valid =
            gr < rows && gb < K/16;

        uint32_t scale = 0;

        if (valid) {
            scale = fold_scale(
                scales[gb*rows + gr]
            );
        }

        #pragma unroll
        for (int h = 0; h < 2; ++h) {

            uint4 r = make_uint4(0,0,0,0);

            if (valid) {
                int kw = gb*2 + h;

                r = fold_frag(
                    load_frag<MODE>(
                        packed, expanded,
                        kw*rows + gr
                    ),
                    scale
                );
            }

            int w = kb*2 + h;

            tile[w][0][row] = r.x;
            tile[w][1][row] = r.y;
            tile[w][2][row] = r.z;
            tile[w][3][row] = r.w;
        }
    }
}




// Keep the next tile in its original compressed
// representation until the current HMMA finishes.

constexpr int FP16_PREFOLDED = 99;

template<int MODE, int ROWS>
struct PrefetchTile {

    static constexpr int COUNT =
        (BK/16)*ROWS;

    static constexpr int SLOTS =
        (COUNT + GEMM_THREADS - 1) /
        GEMM_THREADS;

    using Word = typename std::conditional<
        (MODE == FP16_PREEXPANDED || MODE == FP16_PREFOLDED),
        uint4,
        uint32_t
    >::type;

    Word words[SLOTS][2];
    uint32_t scales[SLOTS];
};


template<int MODE, int ROWS>
__device__ __forceinline__
void prefetch_tile(
    const uint32_t* packed,
    const uint4* expanded,
    const uint8_t* scales,
    PrefetchTile<MODE, ROWS>& pf,
    int row0,
    int k0,
    int rows,
    int K
) {
    using P = PrefetchTile<MODE, ROWS>;
    using Word = typename P::Word;

    #pragma unroll
    for (int slot = 0; slot < P::SLOTS; ++slot) {

        int i = threadIdx.x
              + slot * GEMM_THREADS;

        int row = i % ROWS;
        int kb  = i / ROWS;

        int gr = row0 + row;
        int gb = k0/16 + kb;

        bool valid =
            i < P::COUNT &&
            gr < rows &&
            gb < K/16;

        pf.scales[slot] = 0;
        pf.words[slot][0] = Word{};
        pf.words[slot][1] = Word{};

        if (valid) {

            if constexpr (MODE != FP16_PREFOLDED) {
                pf.scales[slot] =
                    scales[gb*rows + gr];
            }

            #pragma unroll
            for (int h = 0; h < 2; ++h) {

                int ix = (gb*2+h)*rows+gr;

                if constexpr (
                    (MODE == FP16_PREEXPANDED || MODE == FP16_PREFOLDED)
                ) {
                    pf.words[slot][h] =
                        expanded[ix];
                } else {
                    pf.words[slot][h] =
                        packed[ix];
                }
            }
        }
    }
}



__device__ __forceinline__
int bank_row(int row) {
    return row ^ (((row >> 3) & 1) << 2);
}

template<int MODE, int ROWS, bool SWIZZLE_B = false>
__device__ __forceinline__
void commit_tile(
    const PrefetchTile<MODE, ROWS>& pf,
    uint4 tile[BK/8][ROWS]
) {
    using P = PrefetchTile<MODE, ROWS>;

    #pragma unroll
    for (int slot = 0; slot < P::SLOTS; ++slot) {

        int i = threadIdx.x
              + slot * GEMM_THREADS;

        if (i < P::COUNT) {

            int row = i % ROWS;

            if constexpr (SWIZZLE_B)
                row = bank_row(row);
            int kb  = i / ROWS;

            uint32_t scale = 0;
            if constexpr (MODE != FP16_PREFOLDED) {
                scale = fold_scale(pf.scales[slot]);
            }

            #pragma unroll
            for (int h = 0; h < 2; ++h) {

                uint4 r;

                if constexpr (
                    (MODE == FP16_PREEXPANDED || MODE == FP16_PREFOLDED)
                ) {
                    r = pf.words[slot][h];
                } else {
                    r = decode<MODE>(
                        pf.words[slot][h]
                    );
                }

                if constexpr (MODE != FP16_PREFOLDED) {
                    r = fold_frag(r, scale);
                }

                int w = kb*2 + h;

                tile[w][row] = r;
            }
        }
    }
}

template<int MODE, bool A_FOLDED = false>
__global__
#if MIN_BLOCKS > 0
__launch_bounds__(GEMM_THREADS, MIN_BLOCKS)
#endif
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
    __shared__ uint4 as[PIPE_BUFFERS][BK/8][BM];
    __shared__ uint4 bs[PIPE_BUFFERS][BK/8][BN];



    static_assert(
        (GROUP_M & (GROUP_M-1)) == 0
    );

    const int mtile =
        blockIdx.y * GROUP_M +
        (blockIdx.x & (GROUP_M-1));

    const int ntile =
        blockIdx.x / GROUP_M;

    const int m0 = mtile * BM;
    const int n0 = ntile * BN;

    // CTA-uniform early exit, before barriers.
    if (m0 >= M)
        return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    constexpr int WARPS_N = BN / WARP_N;

    const int wm = (warp / WARPS_N) * WARP_M;
    const int wn = (warp % WARPS_N) * WARP_N;

    const int group = (lane >> 2) & 3;

    const int idx =
        (lane & 3) +
        ((lane & 16) ? 4 : 0);

    // Multiple independent output tiles per warp.
    const int bidx =
        bank_row(group*8 + idx);

    float acc[WM][WN][8] = {};


    constexpr int AMODE =
        A_FOLDED ? FP16_PREFOLDED : MODE;

    PrefetchTile<AMODE, BM> pa;
    PrefetchTile<MODE, BN> pb;

    // First tile: load and commit synchronously.

    prefetch_tile<AMODE, BM>(
        A, Ae, Sa, pa, m0, 0, M, K
    );

    prefetch_tile<MODE, BN>(
        B, Be, Sb, pb, n0, 0, N, K
    );

    commit_tile<AMODE, BM>(pa, as[0]);
    commit_tile<MODE, BN, true>(pb, bs[0]);

    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {

        const int cur =
            (k0/BK) % PIPE_BUFFERS;

        const int next_k = k0 + BK;

        const bool has_next =
            next_k < K;

        // Issue next tile's global loads before HMMA.
        // Keep packed FP4 data in registers.

        if (has_next) {

            prefetch_tile<AMODE, BM>(
                A, Ae, Sa, pa,
                m0, next_k, M, K
            );

            prefetch_tile<MODE, BN>(
                B, Be, Sb, pb,
                n0, next_k, N, K
            );
        }

        DO_PRAGMA(unroll K_UNROLL)
        
        for (int w = 0; w < BK/8; w += 2) {

            uint4 ar[WM];
            uint4 br[WN];
            uint4 an[WM];

            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                ar[mi] = as[cur][w]
                    [wm + mi*8 + idx];
            }

            #pragma unroll
            for (int ni = 0; ni < WN; ++ni) {
                br[ni] = bs[cur][w]
                    [wn + ni*32 + bidx];
            }

            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                an[mi] = as[cur][w+1]
                    [wm + mi*8 + idx];
            }

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int mi = 0; mi < WM; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < WN; ++ni) {
                        mma884(
                            acc[mi][ni],
                            h ? ar[mi].z : ar[mi].x,
                            h ? ar[mi].w : ar[mi].y,
                            h ? br[ni].z : br[ni].x,
                            h ? br[ni].w : br[ni].y
                        );
                    }
                }
            }

            #pragma unroll
            for (int ni = 0; ni < WN; ++ni) {
                br[ni] = bs[cur][w+1]
                    [wn + ni*32 + bidx];
            }

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int mi = 0; mi < WM; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < WN; ++ni) {
                        mma884(
                            acc[mi][ni],
                            h ? an[mi].z : an[mi].x,
                            h ? an[mi].w : an[mi].y,
                            h ? br[ni].z : br[ni].x,
                            h ? br[ni].w : br[ni].y
                        );
                    }
                }
            }

        }

        if (has_next) {

            if constexpr (PIPE_BUFFERS == 1) {
                // Ensure all warps have finished
                // reading the current tile.
                __syncthreads();
            }

            const int dst =
                (cur + 1) % PIPE_BUFFERS;

            commit_tile<AMODE, BM>(
                pa, as[dst]
            );

            commit_tile<MODE, BN, true>(
                pb, bs[dst]
            );

            // All next-tile writes must finish
            // before any warp begins reading.
            __syncthreads();
        }
    }


    const float scale =
        global_scale * 0x1p14f;

    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) {

            #pragma unroll
            for (int j = 0; j < 8; j += 2) {

                int row = m0 + wm + mi*8
                        + (lane & 1)
                        + (j & 2)
                        + ((lane & 16) ? 4 : 0);

                int col = n0 + wn + ni*32
                        + group*8
                        + (lane & 2)
                        + (j & 4);

                if (row < M && col + 1 < N) {

                    float2 v = make_float2(
                        acc[mi][ni][j] * scale,
                        acc[mi][ni][j+1] * scale
                    );

                    *reinterpret_cast<float2*>(
                        C + size_t(row)*N + col
                    ) = v;
                }
            }
        }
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


__global__ void prefold_activation(
    const uint32_t* __restrict__ packed,
    const uint8_t* __restrict__ scales,
    uint4* __restrict__ folded,
    int M, int K
) {
    size_t i = size_t(blockIdx.x)*blockDim.x
             + threadIdx.x;

    if (i >= size_t(M)*(K/16))
        return;

    int row = i % M;
    int kb  = i / M;

    uint32_t scale = fold_scale(scales[i]);

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        size_t ix = size_t(2*kb+h)*M + row;

        folded[ix] = fold_frag(
            decode<BREV_PRMT>(packed[ix]),
            scale
        );
    }
}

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

    uint4* dfa;
    CUDA(cudaMalloc(&dfa, size_t(M)*K*2));

    float* dc;

    size_t count = size_t(M)*N;

    CUDA(cudaMalloc(
        &dc, count*sizeof(float)
    ));


    dim3 blocks(
        ((N + BN - 1) / BN) * GROUP_M,
        (((M + BM - 1) / BM) + GROUP_M - 1)
            / GROUP_M
    );

    int resident = 0;

    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &resident,
        gemm_w4a4<BREV_PRMT>,
        GEMM_THREADS,
        0
    ));

    printf("Warp tile: %dx%d\n",
           WARP_M, WARP_N);

    printf(
        "CTA: %dx%dx%d, threads=%d, "
        "SMEM=%.2f KiB, resident=%d\n",
        BM, BN, BK,
        GEMM_THREADS,
        (BM+BN)*BK*2.0*PIPE_BUFFERS/1024,
        resident
    );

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


    auto launch_prefold = [&]() {
        size_t blocks_a =
            (size_t(M)*(K/16) + 255)/256;

        prefold_activation<<<blocks_a,256>>>(
            da, sa, dfa, M, K
        );
    };

    auto launch_mixed = [&]() {
        gemm_w4a4<BREV_PRMT, true>
            <<<blocks, GEMM_THREADS>>>(
                da, db, dfa, dbe,
                sa, sb, dc, M, N, K, G
            );
    };

    auto launch_full = [&]() {
        launch_prefold();
        launch_mixed();
    };

    float tpre = time_ms(launch_prefold);

    launch_prefold();
    CUDA(cudaDeviceSynchronize());

    float tmix = time_ms(launch_mixed);
    float tfull = time_ms(launch_full);

    CUDA(cudaGetLastError());

    std::vector<float> cmixed(count);

    CUDA(cudaMemcpy(
        cmixed.data(), dc,
        count*sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    if (std::memcmp(
        c4.data(), cmixed.data(),
        count*sizeof(float)
    ) != 0) {
        fprintf(stderr, "PREFOLD bitwise mismatch\n");
        return 8;
    }

    float tbase2 = time_ms(launch_fp4);

    printf("\n===== Activation Pre-fold A/B =====\n");
    printf("PREFOLD bitwise comparison: PASS\n");

    printf("BASELINE:  %.4f ms\n", t4);
    printf("PREFOLD:   %.4f ms\n", tpre);
    printf("MIXED:     %.4f ms\n", tmix);
    printf("FULL:      %.4f ms\n", tfull);
    printf("BASELINE2: %.4f ms\n", tbase2);

    printf("GEMM speedup: %.4fx\n", t4/tmix);
    printf("FULL speedup: %.4fx\n", t4/tfull);

    printf("MIXED TFLOPS: %.3f\n",
        2.0*M*N*K/(tmix*1e9));

    printf("FULL TFLOPS:  %.3f\n",
        2.0*M*N*K/(tfull*1e9));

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
    CUDA(cudaFree(dfa));
    CUDA(cudaFree(dae));
    CUDA(cudaFree(dbe));
    CUDA(cudaFree(sa));
    CUDA(cudaFree(sb));
    CUDA(cudaFree(dc));

    return 0;
}
