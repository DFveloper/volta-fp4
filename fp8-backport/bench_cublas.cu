#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>

#define CUDA(x) do { \
    auto e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

#define BLAS(x) do { \
    auto e = (x); \
    if (e != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error: %d\n", int(e)); \
        exit(2); \
    } \
} while (0)

// Generate finite E4M3FN values in FP16.
__global__ void init(
    half* dst, size_t n, unsigned seed
) {
    size_t i = size_t(blockIdx.x)
             * blockDim.x + threadIdx.x;

    if (i >= n) return;

    uint32_t x = uint32_t(i) + seed;
    x ^= x >> 16;
    x *= 0x7feb352d;
    x ^= x >> 15;
    x *= 0x846ca68b;
    x ^= x >> 16;

    unsigned q = x & 255u;

    // Exclude E4M3FN NaN.
    if ((q & 127u) == 127u)
        q ^= 1u;

    int e = (q >> 3) & 15;
    int m = q & 7;

    float v = e
        ? ldexpf(float(8+m), e-10)
        : ldexpf(float(m), -9);

    if (q & 128u) v = -v;

    dst[i] = __float2half(v);
}

int main(int argc, char** argv) {

    int M = argc > 1 ? atoi(argv[1]) : 1024;
    int N = argc > 2 ? atoi(argv[2]) : 4096;
    int K = argc > 3 ? atoi(argv[3]) : 4096;
    int reps = argc > 4 ? atoi(argv[4]) : 100;

    cudaDeviceProp prop;
    CUDA(cudaGetDeviceProperties(&prop, 0));

    printf("GPU: %s | SMs: %d\n",
           prop.name, prop.multiProcessorCount);

    half *A, *B;
    float *C;

    size_t na = size_t(M)*K;
    size_t nb = size_t(N)*K;

    CUDA(cudaMalloc(&A, na*sizeof(half)));
    CUDA(cudaMalloc(&B, nb*sizeof(half)));
    CUDA(cudaMalloc(&C, size_t(M)*N*sizeof(float)));

    init<<<(na+255)/256,256>>>(A,na,123);
    init<<<(nb+255)/256,256>>>(B,nb,456);

    CUDA(cudaDeviceSynchronize());

    cublasHandle_t h;
    BLAS(cublasCreate(&h));

    BLAS(cublasSetMathMode(h, CUBLAS_TENSOR_OP_MATH));

    float alpha = 1.0f;
    float beta = 0.0f;

    auto run = [&]() {
        BLAS(cublasGemmEx(
            h,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            B, CUDA_R_16F, K,
            A, CUDA_R_16F, K,
            &beta,
            C, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
    };

    for (int i=0; i<10; ++i)
        run();

    CUDA(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));

    CUDA(cudaEventRecord(start));

    for (int i=0; i<reps; ++i)
        run();

    CUDA(cudaEventRecord(stop));
    CUDA(cudaEventSynchronize(stop));

    float ms;
    CUDA(cudaEventElapsedTime(&ms,start,stop));

    ms /= reps;

    double tf = 2.0*M*N*K / (ms*1e9);

    printf("M=%d N=%d K=%d\n",M,N,K);
    printf("cuBLAS FP16/FP32: %.6f ms | %.3f TFLOPS\n",
           ms,tf);

    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
    BLAS(cublasDestroy(h));

    CUDA(cudaFree(A));
    CUDA(cudaFree(B));
    CUDA(cudaFree(C));
}
