import re
from pathlib import Path
from statistics import median

rows = []

for d in Path("results").glob("r*_c*_t*_u*"):

    R, C, T, U = map(
        int,
        re.fullmatch(
            r"r(\d+)_c(\d+)_t(\d+)_u(\d+)",
            d.name
        ).groups()
    )

    results = {}

    for p in d.glob("result-*.log"):
        for line in p.read_text().splitlines():
            m = re.match(
                r"(\S+)\s+PASS.*?"
                r"([\d.]+)\s+TFLOP/s",
                line
            )

            if m:
                results.setdefault(
                    m[1], []
                ).append(float(m[2]))

    if not all(
        k in results for k in
        ["BREV_PRMT", "FP16_PREEXPANDED"]
    ):
        continue

    fp4 = median(results["BREV_PRMT"])
    fp16 = median(results["FP16_PREEXPANDED"])

    resources = (d / "resources.txt").read_text()

    m = re.search(
        r"Function [^\n]*fused_kernelILi2E[^\n]*\n"
        r"\s*REG:(\d+)",
        resources
    )

    regs = int(m[1]) if m else 0

    # SM70 theoretical occupancy estimate.
    # Register allocation granularity: 256 per warp.

    rounded = ((regs + 7) // 8) * 8

    if rounded:
        blocks = min(
            32,
            2048 // T,
            65536 // (rounded * T)
        )

        occupancy = blocks * T / 2048 * 100
    else:
        occupancy = 0

    rows.append((
        fp4, fp16, R, C, T, U,
        regs, occupancy
    ))

rows.sort(reverse=True)

print(
    f"{'FP4 TF':>9} {'FP16 TF':>9} "
    f"{'Ratio':>8} {'R':>3} {'C':>3} "
    f"{'T':>4} {'U':>3} {'REG':>4} "
    f"{'OCC~':>7}"
)

print("-" * 70)

for fp4, fp16, R, C, T, U, regs, occ in rows:
    print(
        f"{fp4:9.3f} {fp16:9.3f} "
        f"{fp4/fp16:7.2%} "
        f"{R:3d} {C:3d} {T:4d} "
        f"{U:3d} {regs:4d} {occ:6.1f}%"
    )
