#define main previous_cublas_main
#include "bench_cublas.cu"
#undef main

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/layout/matrix.h>

#include <algorithm>
#include <vector>

#ifndef BM
#define BM 128
#endif
#ifndef BN
#define BN 128
#endif
#ifndef BK
#define BK 32
#endif
#ifndef WM
#define WM 64
#endif
#ifndef WN
#define WN 64
#endif

#include "kernel_padded.cuh"

using Gemm = cutlass::gemm::device::Gemm<
    cutlass::uint4b_t,
    cutlass::layout::RowMajor,

    cutlass::uint4b_t,
    cutlass::layout::ColumnMajor,

    float,
    cutlass::layout::RowMajor,

    float,

    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm70,

    cutlass::gemm::GemmShape<BM,BN,BK>,
    cutlass::gemm::GemmShape<WM,WN,BK>,
    cutlass::gemm::GemmShape<8,8,4>,

    cutlass::epilogue::thread::LinearCombination<
        float,4,float,float>,

    cutlass::gemm::threadblock::
        GemmIdentityThreadblockSwizzle<>,

    2,8,8,false,cutlass::arch::OpMultiplyAdd
>;

#define CUTLASS_CHECK(x) do { \
    auto e=(x); \
    if(e!=cutlass::Status::kSuccess) { \
        fprintf(stderr,"CUTLASS error: %d\n",int(e)); \
        exit(3); \
    } \
} while(0)

template<typename F>
float measure(F run, int reps) {

    for(int i=0;i<10;++i)
        run();

    CUDA(cudaDeviceSynchronize());

    cudaEvent_t a,b;
    CUDA(cudaEventCreate(&a));
    CUDA(cudaEventCreate(&b));

    CUDA(cudaEventRecord(a));

    for(int i=0;i<reps;++i)
        run();

    CUDA(cudaEventRecord(b));
    CUDA(cudaEventSynchronize(b));

    float ms;
    CUDA(cudaEventElapsedTime(&ms,a,b));

    CUDA(cudaEventDestroy(a));
    CUDA(cudaEventDestroy(b));

    return ms/reps;
}



__device__ uint32_t hash4(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352d;
    x ^= x >> 15;
    x *= 0x846ca68b;
    x ^= x >> 16;
    return x;
}

__device__ float e2m1_ref(unsigned q) {
    const float v[8] = {
        0.0f, 0.5f, 1.0f, 1.5f,
        2.0f, 3.0f, 4.0f, 6.0f
    };
    return q & 8 ? -v[q&7] : v[q&7];
}

__device__ float e4m3_ref(unsigned q) {
    int e = (q >> 3) & 15;
    int m = q & 7;

    return ldexpf(
        float(e ? 8+m : m),
        e ? e-10 : -9
    );
}


__device__ uint32_t encode4(unsigned q, int j) {
    uint32_t enc =
        ((q&8u)<<4) | ((q&7u)<<1);

    if (j&4)
        enc = __brev(enc)>>24;

    unsigned byte =
        (0x13022031u>>(4*j))&3u;

    return enc<<(byte*8);
}

__global__ void init_nvfp4(
    cutlass::uint4b_t* dst,
    half* ref,
    size_t blocks,
    int rows, size_t physical_rows, int K,
    unsigned seed
) {
    size_t i = size_t(blockIdx.x)
             * blockDim.x + threadIdx.x;

    if(i >= blocks) return;


    uint8_t* base =
        reinterpret_cast<uint8_t*>(dst);

    uint32_t* data =
        reinterpret_cast<uint32_t*>(base);

    uint8_t* scales =
        base + size_t(physical_rows)*K/2;

    const size_t row = i/(K/64);
    const size_t kb = i%(K/64);

    if (row >= size_t(rows)) {

        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            data[(kb*8+w)*physical_rows+row] = 0;
        }

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            scales[(kb*4+sub)*physical_rows+row] = 0;
        }

        return;
    }


    for(int sub=0; sub<4; ++sub) {

        unsigned code =
            hash4(uint32_t(i*4+sub)+seed)%127;

        
        scales[(kb*4+sub)*physical_rows+row] =
            uint8_t(code == 127u ? 0u : code < 8u ? ((0x7e7c7a7874706800ULL >> (code*8)) & 255u) : code + 120u);


        float scale = e4m3_ref(code);

        uint32_t w0=0, w1=0;

        for(int j=0; j<8; ++j) {

            uint32_t x = hash4(
                uint32_t(i*64+sub*16+j)
                + seed*13
            );

            unsigned a = x & 15;
            unsigned b = (x>>8) & 15;

            w0 |= encode4(a,j);
            w1 |= encode4(b,j);

            ref[i*64+sub*16+j] =
                __float2half_rn(e2m1_ref(a)*scale);

            ref[i*64+sub*16+j+8] =
                __float2half_rn(e2m1_ref(b)*scale);
        }


        const size_t w = kb*8+sub*2;

        data[w*physical_rows+row] = w0;
        data[(w+1)*physical_rows+row] = w1;

    }
}

int main(int argc,char** argv) {

    int M=argc>1?atoi(argv[1]):1024;
    int N=argc>2?atoi(argv[2]):4096;
    int K=argc>3?atoi(argv[3]):4096;
    int reps=argc>4?atoi(argv[4]):100;

    if(M<=0 || N<=0 || K<=0 || reps<=0 || K%64 || N%4)
        return 1;


    
    const size_t MP =
        ((size_t(M)+BM-1)/BM)*BM;

    const size_t NP =
        ((size_t(N)+BN-1)/BN)*BN;

    if (K%64 || K%BK ||

        uint64_t(std::max(MP,NP))*K/64*36
            >= (1ull<<32)) {
        fprintf(stderr,
            "Direct iterator requires aligned shape\n");
        return 1;
    }

    cudaDeviceProp prop;
    CUDA(cudaGetDeviceProperties(&prop,0));

    printf("GPU: %s\n",prop.name);
    printf("NVFP4 fused CUTLASS / FP32 accumulation\n");
    printf("Global input: %zu bytes\n",
           (MP+NP)*K/64*36);
    printf("M=%d N=%d K=%d\n",M,N,K);
    printf("CTA=%dx%dx%d Warp=%dx%dx%d\n",
           BM,BN,BK,WM,WN,BK);

    half *A,*B;
    cutlass::uint4b_t *A8,*B8;
    float *C,*REF;

    size_t na=size_t(M)*K;
    size_t nb=size_t(N)*K;
    size_t nc=size_t(M)*N;

    const size_t pa = MP*K;
    const size_t pb = NP*K;

    printf("Physical M=%zu N=%zu\n", MP, NP);

    printf("Padding bytes: %zu\n",
           ((pa-na)+(pb-nb))/64*36);


    CUDA(cudaMalloc(&A,na*sizeof(half)));
    CUDA(cudaMalloc(&B,nb*sizeof(half)));
    CUDA(cudaMalloc(&A8,pa/64*36));
    CUDA(cudaMalloc(&B8,pb/64*36));
    CUDA(cudaMalloc(&C,nc*sizeof(float)));
    CUDA(cudaMalloc(&REF,nc*sizeof(float)));


    init_nvfp4<<<(pa/64+255)/256,256>>>(
        A8,A,pa/64,M,MP,K,123
    );

    init_nvfp4<<<(pb/64+255)/256,256>>>(
        B8,B,pb/64,N,NP,K,456
    );

    CUDA(cudaMemset(C,0,nc*sizeof(float)));
    CUDA(cudaMemset(REF,0,nc*sizeof(float)));
    CUDA(cudaDeviceSynchronize());

    // Identical A and B for CUTLASS and cuBLAS.
    typename Gemm::Arguments args(
        {M,N,K},
        {A8,K},
        {B8,K},
        {C,N},
        {C,N},
        {16384.0f,0.0f}
    );

    Gemm gemm;

    CUTLASS_CHECK(gemm.can_implement(args));

    size_t workspace_bytes=
        Gemm::get_workspace_size(args);

    void* workspace=nullptr;

    if(workspace_bytes)
        CUDA(cudaMalloc(&workspace,workspace_bytes));

    CUTLASS_CHECK(gemm.initialize(args,workspace));

    auto run_cutlass=[&]() {
        CUTLASS_CHECK(gemm());
    };

    cublasHandle_t h;
    BLAS(cublasCreate(&h));
    BLAS(cublasSetMathMode(h,CUBLAS_TENSOR_OP_MATH));

    float alpha=1.0f,beta=0.0f;

    auto run_cublas=[&]() {
        BLAS(cublasGemmEx(
            h,
            CUBLAS_OP_T,CUBLAS_OP_N,
            N,M,K,
            &alpha,
            B,CUDA_R_16F,K,
            A,CUDA_R_16F,K,
            &beta,
            REF,CUDA_R_32F,N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
    };

    float tc=measure(run_cutlass,reps);
    float tb=measure(run_cublas,reps);

    double flops=2.0*M*N*K;

    printf("CUTLASS : %.6f ms | %.3f TFLOPS\n",
           tc,flops/(tc*1e9));

    printf("cuBLAS  : %.6f ms | %.3f TFLOPS\n",
           tb,flops/(tb*1e9));

    printf("CUTLASS/cuBLAS: %.4fx\n",tb/tc);

    // Validate all output elements.
    std::vector<float> hc(nc),hr(nc);

    CUDA(cudaMemcpy(hc.data(),C,nc*sizeof(float),
                    cudaMemcpyDeviceToHost));

    CUDA(cudaMemcpy(hr.data(),REF,nc*sizeof(float),
                    cudaMemcpyDeviceToHost));

    double max_abs=0.0;
    double max_ref=0.0;

    bool finite=true;

    for(size_t i=0;i<nc;++i) {
        finite &= std::isfinite(hc[i])
               && std::isfinite(hr[i]);

        max_abs=std::max(
            max_abs,
            std::abs(double(hc[i])-double(hr[i]))
        );

        max_ref=std::max(
            max_ref,std::abs(double(hr[i]))
        );
    }

    double error=max_abs/std::max(max_ref,1.0);

    printf("Max abs error: %.9g\n",max_abs);
    printf("Normalized error: %.9g\n",error);

    bool pass=finite && error<5e-5;

    printf("Correctness: %s\n",pass?"PASS":"FAIL");

    BLAS(cublasDestroy(h));

    CUDA(cudaFree(A));
    CUDA(cudaFree(B));
    CUDA(cudaFree(A8));
    CUDA(cudaFree(B8));
    CUDA(cudaFree(C));
    CUDA(cudaFree(REF));

    if(workspace)
        CUDA(cudaFree(workspace));

    return pass?0:4;
}
