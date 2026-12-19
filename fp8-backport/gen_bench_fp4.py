from pathlib import Path
import re

s = Path("bench_cutlass_fp8.cu").read_text()

s = s.replace(
    "cutlass_fp8_sm70.cuh",
    "cutlass_fp4_sm70.cuh"
)

s = s.replace(
    "uint8_t",
    "cutlass::uint4b_t"
)

start = s.index("__global__ void init_fp8(")
end = s.index("int main(", start)

s = s[:start] + r"""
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

__global__ void init_nvfp4(
    cutlass::uint4b_t* dst,
    half* ref,
    size_t blocks,
    unsigned seed
) {
    size_t i = size_t(blockIdx.x)
             * blockDim.x + threadIdx.x;

    if(i >= blocks) return;

    uint8_t* p =
        reinterpret_cast<uint8_t*>(dst)
        + i*36;

    for(int sub=0; sub<4; ++sub) {

        unsigned code =
            hash4(uint32_t(i*4+sub)+seed)%127;

        p[sub] = uint8_t(code);

        float scale = e4m3_ref(code);

        for(int j=0; j<8; ++j) {

            uint32_t x = hash4(
                uint32_t(i*64+sub*16+j)
                + seed*13
            );

            unsigned a = x & 15;
            unsigned b = (x>>8) & 15;

            p[4+sub*8+j] =
                uint8_t(a | (b<<4));

            ref[i*64+sub*16+j] =
                __float2half_rn(e2m1_ref(a)*scale);

            ref[i*64+sub*16+j+8] =
                __float2half_rn(e2m1_ref(b)*scale);
        }
    }
}

""" + s[end:]

s = s.replace(
    "FP8 fused CUTLASS",
    "NVFP4 fused CUTLASS"
)

s = s.replace(
    "size_t(M+N)*K);",
    "size_t(M+N)*K/64*36);"
)

s = s.replace(
    "if(M<=0 || N<=0 || K<=0 || reps<=0)",
    "if(M<=0 || N<=0 || K<=0 || reps<=0"
    " || K%64 || N%4)"
)

for name, count in [("A8","na"), ("B8","nb")]:
    s = s.replace(
        f"cudaMalloc(&{name},{count})",
        f"cudaMalloc(&{name},{count}/64*36)"
    )

start = s.index("    init<<<")
end = s.index("    CUDA(cudaMemset(C", start)

s = s[:start] + """
    init_nvfp4<<<(na/64+255)/256,256>>>(
        A8,A,na/64,123
    );

    init_nvfp4<<<(nb/64+255)/256,256>>>(
        B8,B,nb/64,456
    );

""" + s[end:]

# Each folded operand is the logical value / 128.
# Restore both operand scales in the epilogue.
s = s.replace(
    "{65536.0f,0.0f}",
    "{16384.0f,0.0f}"
)

# Retain the existing FP8 benchmark helpers.
Path("bench_cutlass_fp4.cu").write_text(s)

print("Generated bench_cutlass_fp4.cu")
