from pathlib import Path
import sys

d = Path(sys.argv[1])
src = (d / "old.cu").read_text()

def once(s, old, new):
    assert s.count(old) == 1, repr(old)
    return s.replace(old, new, 1)

start = src.index("struct gemm_tile {")
start = src.index(
    "template<int ROWS, bool WEIGHT = false>",
    start
)
end = src.index(
    "static __device__ __forceinline__ int bank_row",
    start
)

part = src[start:end]

part = once(
    part,
    "template<int ROWS, bool WEIGHT = false>",
    """template<int ROWS, bool WEIGHT = false,
             int SLOT_BEGIN = 0, int SLOT_END = -1>"""
)

part = once(
    part,
    "for (int slot = 0; slot < prefetch<ROWS>::slots; ++slot)",
    """for (int slot = SLOT_BEGIN;
             slot < (SLOT_END < 0
                 ? prefetch<ROWS>::slots : SLOT_END);
             ++slot)"""
)

src = src[:start] + part + src[end:]

early = """            if (has_next) {
                load<BM>(a, sa, pa, m0, k0 + BK, rows, k);
                load<BN, true>(b, sb, pb, n0, k0 + BK, n, k);
            }"""

late = """            if (has_next) {
                __syncthreads();
                commit<BM>(pa, as);"""

cond = (
    "BM == 128 && BN == 64 && BK == 64 && "
    "WM == 2 && WN == 2 && !SPLIT && !ID"
)

for early_slot in (0, 1):
    late_slot = 1 - early_slot

    e = f"""            if (has_next) {{
                if constexpr ({cond}) {{
                    static_assert(prefetch<BM>::slots == 2);
                    load<BM, false, {early_slot}, {early_slot+1}>(
                        a, sa, pa, m0, k0 + BK, rows, k);
                }} else {{
                    load<BM>(a, sa, pa, m0, k0 + BK, rows, k);
                }}
                load<BN, true>(b, sb, pb, n0, k0 + BK, n, k);
            }}"""

    l = f"""            if (has_next) {{
                if constexpr ({cond}) {{
                    load<BM, false, {late_slot}, {late_slot+1}>(
                        a, sa, pa, m0, k0 + BK, rows, k);
                }}
                __syncthreads();
                commit<BM>(pa, as);"""

    variant = once(src, early, e)
    variant = once(variant, late, l)

    name = f"half_a{early_slot}"
    (d / f"{name}.cu").write_text(variant)
    print(f"Generated {name}")
