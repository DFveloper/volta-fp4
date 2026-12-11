
#include <cublas_v2.h>
#include <random>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdlib>

#define CHECK_CUDA(x) do {                         \
    cudaError_t e = (x);                            \
    if (e != cudaSuccess) {                        \
        fprintf(stderr, "%s\n",                   \
                cudaGetErrorString(e));           \
        std::exit(1);                             \
    }                                             \
} while (0)

#define CHECK_BLAS(x) do {                         \
    cublasStatus_t e = (x);                        \
    if (e != CUBLAS_STATUS_SUCCESS) {             \
        fprintf(stderr, "cuBLAS error: %d\n", e);  \
        std::exit(1);                             \
    }                                             \
} while (0)

template<class T>
T* upload_compare(const std::vector<T>& v) {
    T* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, v.size()*sizeof(T)));
    CHECK_CUDA(cudaMemcpy(
        d, v.data(), v.size()*sizeof(T),
        cudaMemcpyHostToDevice
    ));
    return d;
}

struct CompareMatrix {
    uint32_t* packed;
    uint8_t* scales;
    __half* fp16;
};

CompareMatrix make_compare_matrix(
    int rows, int K, unsigned seed
) {
    std::mt19937 rng(seed);

    std::vector<uint32_t> p(size_t(rows)*K/8);
    std::vector<uint8_t> s(size_t(rows)*K/16);
    std::vector<__half> h(size_t(rows)*K);

    const int mag[8] = {0,1,2,3,4,6,8,12};

    for (int kb = 0; kb < K/16; ++kb) {
        for (int r = 0; r < rows; ++r) {

            uint8_t x = rng()%127;
            s[size_t(kb)*rows+r] = x;

            int e = (x>>3)&15;
            int m = x&7;

            float sc = std::ldexp(
                float(e ? 8+m : m),
                e ? e-10 : -9
            );

            for (int w = 0; w < 2; ++w) {
                uint8_t q[8];

                for (int j = 0; j < 8; ++j) {
                    q[j] = rng()%16;

                    float v = mag[q[j]&7]
                            * sc * 0x1p-8f;

                    if (q[j]&8) v = -v;

                    h[size_t(r)*K+kb*16+w*8+j]
                        = __float2half_rn(v);
                }

                p[size_t(kb*2+w)*rows+r]
                    = pack_brev(q);
            }
        }
    }

    return {
        upload_compare(p),
        upload_compare(s),
        upload_compare(h)
    };
}


__global__ void evict_l2_kernel(
    const uint32_t* __restrict__ buf,
    uint32_t* __restrict__ sink,
    int words
) {
    int tid = blockIdx.x*blockDim.x
            + threadIdx.x;

    int stride = gridDim.x*blockDim.x;

    uint32_t sum = 0;

    for (int i=tid; i<words; i+=stride) {
        sum += __ldcg(buf+i);
    }

    sink[tid] = sum;
}

template<class F>
double compare_time(F launch) {

    const char* env = std::getenv("COLD_CACHE");
    bool cold = env && std::atoi(env) != 0;

    constexpr int WORDS = 16*1024*1024;
    constexpr int BLOCKS = 256;
    constexpr int THREADS = 256;

    uint32_t *buf = nullptr, *sink = nullptr;

    if (cold) {
        CHECK_CUDA(cudaMalloc(
            &buf, size_t(WORDS)*4
        ));

        CHECK_CUDA(cudaMalloc(
            &sink, BLOCKS*THREADS*4
        ));

        CHECK_CUDA(cudaMemset(
            buf, 0, size_t(WORDS)*4
        ));
    }

    cudaEvent_t a,b;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));

    auto evict = [&]() {
        if (cold) {
            evict_l2_kernel<<<BLOCKS,THREADS>>>(
                buf,sink,WORDS
            );
        }
    };

    for (int i=0; i<5; ++i) {
        evict();
        launch();
    }

    std::vector<float> times;

    for (int i=0; i<20; ++i) {

        evict();

        CHECK_CUDA(cudaEventRecord(a));

        launch();

        CHECK_CUDA(cudaEventRecord(b));
        CHECK_CUDA(cudaEventSynchronize(b));
        CHECK_CUDA(cudaGetLastError());

        float ms;
        CHECK_CUDA(cudaEventElapsedTime(
            &ms,a,b
        ));

        times.push_back(ms);
    }

    std::sort(times.begin(),times.end());

    double median =
        (times[9]+times[10])*0.5;

    CHECK_CUDA(cudaEventDestroy(a));
    CHECK_CUDA(cudaEventDestroy(b));

    if (cold) {
        CHECK_CUDA(cudaFree(buf));
        CHECK_CUDA(cudaFree(sink));
    }

    return median;
}



__global__ void splitk_reduce(
    const float* __restrict__ partial,
    float* __restrict__ out,
    size_t count,
    int splits
) {
    size_t i =
        size_t(blockIdx.x)*blockDim.x
        + threadIdx.x;

    if (i >= count) return;

    float sum = 0.0f;

    for (int z = 0; z < splits; ++z) {
        sum += partial[size_t(z)*count+i];
    }

    out[i] = sum;
}

int main(int argc, char** argv) {
    int M = argc>1 ? atoi(argv[1]) : 4096;
    int N = argc>2 ? atoi(argv[2]) : 4096;
    int K = argc>3 ? atoi(argv[3]) : 4096;

    if (M<=0 || N<=0 || K<=0 ||
        N%32 || K%16) {
        fprintf(stderr,"Unsupported shape\n");
        return 1;
    }

    CHECK_CUDA(cudaSetDevice(0));

    
    auto A = make_compare_matrix(M,K,123);

    std::mt19937 arng(987);
    std::normal_distribution<float> normal(
        0.0f,1.0f
    );

    std::vector<__half> raw_host(
        size_t(M)*K
    );

    for (auto& v : raw_host) {
        v=__float2half_rn(normal(arng));
    }

    __half* raw = upload_compare(raw_host);

    int qblocks =
        (M*(K/16)+QUANT_THREADS/8-1)
        /(QUANT_THREADS/8);

    // Produce matching FP16 reference once.
    quant_activation
        <<<qblocks,QUANT_THREADS>>>(
            raw,A.packed,A.scales,A.fp16,M,K
        );

    CHECK_CUDA(cudaDeviceSynchronize());

    
    if (std::getenv("VERIFY_QUANT")) {

        size_t np = size_t(M)*K/8;
        size_t ns = size_t(M)*K/16;

        std::vector<uint32_t> p0(np),p1(np);
        std::vector<uint8_t> s0(ns),s1(ns);

        CHECK_CUDA(cudaMemcpy(
            p0.data(),A.packed,np*4,
            cudaMemcpyDeviceToHost
        ));

        CHECK_CUDA(cudaMemcpy(
            s0.data(),A.scales,ns,
            cudaMemcpyDeviceToHost
        ));

        int old_blocks =
            (M*(K/16)+QUANT_THREADS/32-1)
            /(QUANT_THREADS/32);

        quant_activation_original
            <<<old_blocks,QUANT_THREADS>>>(
                raw,A.packed,A.scales,
                nullptr,M,K
            );

        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(
            p1.data(),A.packed,np*4,
            cudaMemcpyDeviceToHost
        ));

        CHECK_CUDA(cudaMemcpy(
            s1.data(),A.scales,ns,
            cudaMemcpyDeviceToHost
        ));

        if (p0 != p1 || s0 != s1) {
            fprintf(stderr,
                "Quantizer bitwise check FAILED\n");
            return 3;
        }

        printf("Quantizer bitwise check: PASS\n");
    }

    std::vector<__half> quant_host(
        size_t(M)*K
    );

    CHECK_CUDA(cudaMemcpy(
        quant_host.data(),A.fp16,
        quant_host.size()*sizeof(__half),
        cudaMemcpyDeviceToHost
    ));

    double qe=0, qr=0;

    for (size_t i=0;i<raw_host.size();++i) {
        double a=__half2float(raw_host[i]);
        double b=__half2float(quant_host[i]);

        qe+=(a-b)*(a-b);
        qr+=a*a;
    }

    printf("Activation L2 error: %.9g\n",
           std::sqrt(qe/std::max(qr,1e-30)));

    auto quant = [&]() {
        quant_activation
            <<<qblocks,QUANT_THREADS>>>(
                raw,A.packed,A.scales,
                nullptr,M,K
            );
    };

    const char* qenv =
        std::getenv("QUANT_IN_TIMING");

    bool quant_in_timing =
        !qenv || std::atoi(qenv)!=0;

    auto B = make_compare_matrix(N,K,456);

    float *C4, *C16;

    
    size_t count = size_t(M)*N;

    int requested = argc > 4 ? atoi(argv[4]) : 1;

    int splits = std::max(
        1,
        std::min(requested, (K+BK-1)/BK)
    );

    float* workspace = nullptr;

    if (splits > 1) {
        CHECK_CUDA(cudaMalloc(
            &workspace,
            size_t(splits)*count*sizeof(float)
        ));
    }

    printf("Split-K: %d\n", splits);


    CHECK_CUDA(cudaMalloc(&C4,count*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&C16,count*sizeof(float)));

    cublasHandle_t handle;
    CHECK_BLAS(cublasCreate(&handle));

    const float global_scale = 0.03125f;
    const float alpha = global_scale*0x1p14f;
    const float beta = 0.0f;

    dim3 blocks(
        ((N+BN-1)/BN)*GROUP_M,
        (((M+BM-1)/BM)+GROUP_M-1)/GROUP_M
    );

    
    blocks.z = splits;

    
    auto fp4 = [&]() {
        if (quant_in_timing) quant();

        float* target = splits > 1
            ? workspace
            : C4;

        gemm_w4a4<BREV_PRMT>
            <<<blocks,GEMM_THREADS>>>(
                A.packed,B.packed,
                nullptr,nullptr,
                A.scales,B.scales,
                
    target,M,N,K,global_scale
    );

    if (splits > 1) {
        splitk_reduce
            <<<(count+255)/256, 256>>>(
                workspace, C4,
                count, splits
            );
    }

    };

    // Row-major C = A * transpose(B).
    // Expressed as column-major C^T = B * A^T.
    
    bool use_raw_blas = false;

    auto blas = [&]() {

        CHECK_BLAS(cublasGemmEx(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            N,M,K,
            &alpha,
            B.fp16,CUDA_R_16F,K,
            (use_raw_blas ? raw : A.fp16),CUDA_R_16F,K,
            &beta,
            C16,CUDA_R_32F,N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
    };

    fp4();
    blas();
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> x(count),y(count);

    CHECK_CUDA(cudaMemcpy(
        x.data(),C4,count*sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    CHECK_CUDA(cudaMemcpy(
        y.data(),C16,count*sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    double err2=0, ref2=0, maxerr=0;
    bool finite=true;

    for (size_t i=0; i<count; ++i) {
        double d=double(x[i])-double(y[i]);

        finite &= std::isfinite(x[i])
               && std::isfinite(y[i]);

        err2 += d*d;
        ref2 += double(y[i])*y[i];
        maxerr=std::max(maxerr,std::abs(d));
    }

    double rel=std::sqrt(err2/std::max(ref2,1e-30));

    printf("M=%d N=%d K=%d\n",M,N,K);
    printf("Relative L2: %.9g\n",rel);
    printf("Max error: %.9g\n",maxerr);

    if (!finite || rel>2e-4) {
        fprintf(stderr,"Correctness FAILED\n");
        return 2;
    }

    
    printf("Quantization included: %d\n",
           int(quant_in_timing));

    printf("Quant only: %.3f us\n",
           compare_time(quant)*1000);

    
    // Matched-input correctness has already passed.
    // Now compare against original FP16 activation.

    use_raw_blas = true;

    blas();
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(
        y.data(),C16,count*sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    double raw_err2=0.0;
    double raw_ref2=0.0;
    double raw_dot=0.0;
    double fp4_norm2=0.0;

    for (size_t i=0; i<count; ++i) {
        double a=x[i];
        double b=y[i];

        raw_err2 += (a-b)*(a-b);
        raw_ref2 += b*b;
        raw_dot += a*b;
        fp4_norm2 += a*a;
    }

    printf(
        "Raw activation output L2: %.9g\n",
        std::sqrt(
            raw_err2/std::max(raw_ref2,1e-30)
        )
    );

    printf(
        "Raw activation cosine: %.9g\n",
        raw_dot/std::sqrt(
            std::max(
                raw_ref2*fp4_norm2,1e-30
            )
        )
    );

    printf("Timing baseline: raw FP16 activation\n");

    std::vector<double> t4,t16;



    for (int rep=0; rep<5; ++rep) {
        if (rep&1) {
            t16.push_back(compare_time(blas));
            t4.push_back(compare_time(fp4));
        } else {
            t4.push_back(compare_time(fp4));
            t16.push_back(compare_time(blas));
        }
    }

    std::sort(t4.begin(),t4.end());
    std::sort(t16.begin(),t16.end());

    double flops=2.0*M*N*K;
    double a=t4[2], b=t16[2];

    printf("NVFP4 : %.6f ms | %.3f TFLOPS\n",
           a,flops/a/1e9);
    printf("cuBLAS: %.6f ms | %.3f TFLOPS\n",
           b,flops/b/1e9);
    printf("Speedup: %.4fx\n",b/a);

    CHECK_BLAS(cublasDestroy(handle));

    for (auto mat : {A,B}) {
        CHECK_CUDA(cudaFree(mat.packed));
        CHECK_CUDA(cudaFree(mat.scales));
        CHECK_CUDA(cudaFree(mat.fp16));
    }

    
    if (workspace) {
        CHECK_CUDA(cudaFree(workspace));
    }

    
    CHECK_CUDA(cudaFree(raw));
    CHECK_CUDA(cudaFree(C4));


    CHECK_CUDA(cudaFree(C16));
}

