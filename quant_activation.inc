
#ifndef QUANT_THREADS
#define QUANT_THREADS 64
#endif

static_assert(QUANT_THREADS % 32 == 0);

__global__ void quant_activation(
    const __half* __restrict__ raw,
    uint32_t* __restrict__ packed,
    uint8_t* __restrict__ scales,
    __half* __restrict__ ref,
    int M, int K
) {
    constexpr unsigned MASK = 0xffffffffu;

    int tid = blockIdx.x*blockDim.x
            + threadIdx.x;

    int warp = tid >> 5;
    int lane = tid & 31;

    int blocks = K/16;

    if (warp >= M*blocks) return;

    int row = warp/blocks;
    int kb = warp%blocks;

    size_t off = size_t(row)*K + kb*16;

    float v = lane < 16
        ? __half2float(raw[off+lane])
        : 0.0f;

    float mx = fabsf(v);

    // Warp maximum.
    #pragma unroll
    for (int d=16; d>0; d>>=1) {
        mx = fmaxf(
            mx,
            __shfl_xor_sync(MASK,mx,d)
        );
    }

    // Find the smallest positive E4M3 scale
    // covering the block maximum.
    int code = 0;

    if (lane == 0) {
        int lo=0, hi=126;

        while (lo < hi) {
            int mid=(lo+hi)/2;

            float s =
                2.0f*scale_embed(uint8_t(mid));

            if (6.0f*s < mx)
                lo=mid+1;
            else
                hi=mid;
        }

        code=lo;

        scales[size_t(kb)*M+row] =
            uint8_t(code);
    }

    code = __shfl_sync(MASK,code,0);

    float scale =
        2.0f*scale_embed(uint8_t(code));

    float x = scale > 0
        ? fabsf(v)/scale : 0.0f;

    // E2M1 nearest-level quantization.
    unsigned q =
          unsigned(x >= 0.25f)
        + unsigned(x >= 0.75f)
        + unsigned(x >= 1.25f)
        + unsigned(x >= 1.75f)
        + unsigned(x >= 2.50f)
        + unsigned(x >= 3.50f)
        + unsigned(x >= 5.00f);

    // Optional matched FP16 reference.
    if (ref && lane < 16) {
        const float levels[8] = {
            0,0.5f,1,1.5f,2,3,4,6
        };

        float r=levels[q]*scale;

        ref[off+lane] =
            __float2half_rn(v<0 ? -r : r);
    }

    if (v < 0) q |= 8;

    // Existing BREV encoding.
    uint32_t enc =
        ((q&8)<<4) | ((q&7)<<1);

    int i = lane&7;

    if (i&4) {
        enc = __brev(enc)>>24;
    }

    // Byte indices:
    // 1,3,0,2,2,0,3,1
    unsigned shift =
        ((0x13022031u>>(4*i))&3)*8;

    uint32_t word = enc<<shift;

    #pragma unroll
    for (int d=4; d>0; d>>=1) {
        word |= __shfl_xor_sync(
            MASK,word,d,8
        );
    }

    if (lane == 0 || lane == 8) {
        int w = lane>>3;

        packed[
            size_t(kb*2+w)*M+row
        ] = word;
    }
}

