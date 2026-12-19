from pathlib import Path

def once(s, a, b):
    assert s.count(a) == 1, repr(a)
    return s.replace(a, b, 1)

s = Path("nvfp4_iterator_r2p.cuh").read_text()

s = once(
    s,
    "    unsigned row_mask_;",
    """    unsigned row_mask_;
    bool full_tile_;"""
)

s = once(
    s,
    "        row_mask_ = 0;",
    """        const int tile_start =
            AdvanceRank == 1
            ? offset.row()
            : offset.column();

        constexpr int TileRows =
            AdvanceRank == 1
            ? Shape::kRow
            : Shape::kColumn;

        full_tile_ =
            tile_start + TileRows <= rows;

        row_mask_ = 0;"""
)

anchor = "#if FP4_R2P_MODE == 0"

s = once(
    s,
    anchor,
    r"""
        // CTA-uniform interior fast path.
        if (full_tile_) {

            #pragma unroll
            for (int i=0; i<4; ++i) {

                uint8_t scale;

                cutlass::arch::global_load<uint32_t,4>(
                    frag.words[i],
                    data_ + i*data_step_,
                    true
                );

                cutlass::arch::global_load<uint8_t,1>(
                    scale,
                    scale_ + i*scale_step_,
                    true
                );

                frag.scales[i] = scale;
            }

            return;
        }

""" + anchor
)

Path("nvfp4_iterator_hybrid_r2p.cuh").write_text(s)

s = Path("cutlass_fp4_r2p_sm70.cuh").read_text()
s = once(
    s,
    '"nvfp4_iterator_r2p.cuh"',
    '"nvfp4_iterator_hybrid_r2p.cuh"'
)
Path("cutlass_fp4_hybrid_r2p_sm70.cuh").write_text(s)

s = Path("bench_cutlass_fp4_r2p.cu").read_text()
s = once(
    s,
    '"cutlass_fp4_r2p_sm70.cuh"',
    '"cutlass_fp4_hybrid_r2p_sm70.cuh"'
)
Path("bench_cutlass_fp4_hybrid_r2p.cu").write_text(s)

print("Hybrid R2P generated")
