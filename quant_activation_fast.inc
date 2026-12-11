
// Retain the original kernel for verification.
#define quant_activation quant_activation_original
#include "quant_activation.inc"
#undef quant_activation

__device__ __forceinline__
int fast_scale_code(float mx) {

    if (mx == 0.0f) return 0;

    float t = mx * (128.0f/6.0f);

    int code;

    if (t < 0x1p-6f) {
        // E4M3 subnormal: ceil(t / 2^-9).
        code = __float2int_ru(t*512.0f);
    } else {
        // Round mantissa upward to three bits.
        uint32_t bits = __float_as_uint(t);

        code = int(
            (bits + 0x000fffffu) >> 20
        ) - 960;
    }

    code = max(0,min(126,code));

    // Correct floating-point boundary cases.
    if (code > 0 &&
        12.0f*scale_embed(uint8_t(code-1)) >= mx) {
        --code;
    } else if (
        code < 126 &&
        12.0f*scale_embed(uint8_t(code)) < mx
    ) {
        ++code;
    }

    return code;
}

__device__ __forceinline__
unsigned fast_quant_e2m1(float v, float s) {

    if (s == 0.0f) return 0;

    float x = fabsf(v);

    unsigned q =
          unsigned(x >= s*0.25f)
        + unsigned(x >= s*0.75f)
        + unsigned(x >= s*1.25f)
        + unsigned(x >= s*1.75f)
        + unsigned(x >= s*2.50f)
        + unsigned(x >= s*3.50f)
        + unsigned(x >= s*5.00f);

    return q;
}

__device__ __forceinline__
uint32_t fast_pack8(
    unsigned q,
    int lane,
    unsigned mask
) {
    uint32_t enc =
        ((q&8)<<4) | ((q&7)<<1);

    if (lane&4) {
        enc = __brev(enc)>>24;
    }

    unsigned shift =
        ((0x13022031u>>(4*lane))&3)*8;

    uint32_t word = enc<<shift;

    #pragma unroll
    for (int d=4; d>0; d>>=1) {
        word |= __shfl_xor_sync(
            mask,word,d,8
        );
    }

    return word;
}

__global__ void quant_activation(
    const __half* __restrict__ raw,
    uint32_t* __restrict__ packed,
    uint8_t* __restrict__ scales,
    __half* __restrict__ ref,
    int M, int K
) {
    int tid =
        blockIdx.x*blockDim.x+threadIdx.x;

    int group = tid>>3;
    int lane = tid&7;

    int blocks = K/16;

    bool valid = group < M*blocks;

    unsigned mask = __ballot_sync(
        0xffffffffu,valid
    );

    if (!valid) return;

    int row = group/blocks;
    int kb = group%blocks;

    size_t off = size_t(row)*K+kb*16;

    float v0 = __half2float(raw[off+lane]);
    float v1 = __half2float(raw[off+lane+8]);

    float mx = fmaxf(
        fabsf(v0),fabsf(v1)
    );

    #pragma unroll
    for (int d=4; d>0; d>>=1) {
        mx = fmaxf(
            mx,
            __shfl_xor_sync(mask,mx,d,8)
        );
    }

    int code = 0;

    if (lane == 0) {
        code = fast_scale_code(mx);

        scales[size_t(kb)*M+row] =
            uint8_t(code);
    }

    code = __shfl_sync(mask,code,0,8);

    float scale =
        2.0f*scale_embed(uint8_t(code));

    unsigned q0 =
        fast_quant_e2m1(v0,scale);

    unsigned q1 =
        fast_quant_e2m1(v1,scale);

    if (ref) {
        const float levels[8] = {
            0,0.5f,1,1.5f,2,3,4,6
        };

        ref[off+lane] = __float2half_rn(
            levels[q0]*scale*(v0<0?-1:1)
        );

        ref[off+lane+8] = __float2half_rn(
            levels[q1]*scale*(v1<0?-1:1)
        );
    }

    if (v0<0) q0 |= 8;
    if (v1<0) q1 |= 8;

    uint32_t p0 = fast_pack8(q0,lane,mask);
    uint32_t p1 = fast_pack8(q1,lane,mask);

    if (lane == 0) {
        packed[size_t(kb*2)*M+row] = p0;
        packed[size_t(kb*2+1)*M+row] = p1;
    }
}

