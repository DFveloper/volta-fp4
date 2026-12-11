import re
from pathlib import Path

for M in (128, 1024, 4096):
    rows = []

    for p in Path("raster_fast_results").glob(
        f"*/result_{M}.log"
    ):
        s = p.read_text()

        a = re.search(
            r"NVFP4:.*?([\d.]+) TFLOPS", s
        )
        b = re.search(
            r"FP16\s*:.*?([\d.]+) TFLOPS", s
        )

        if not a or not b:
            continue

        f4, f16 = float(a[1]), float(b[1])

        resources = (
            p.parent / "resources.txt"
        ).read_text()

        reg = re.search(
            r"Function [^\n]*gemm_w4a4ILi2E[^\n]*\n"
            r"\s*REG:(\d+) STACK:(\d+) "
            r"SHARED:(\d+) LOCAL:(\d+)",
            resources
        )

        if reg:
            r, stack, shared, local = map(
                int, reg.groups()
            )
        else:
            r = stack = shared = local = -1

        rows.append((
            f4, f16, p.parent.name,
            r, shared, stack, local
        ))

    print(f"\nM={M}")
    print(
        f"{'TILE':35} "
        f"{'FP4 TF':>9} {'FP16 TF':>9} "
        f"{'RATIO':>8} {'REG':>5} "
        f"{'SMEM':>7} {'STACK':>6} {'LOCAL':>6}"
    )

    for f4,f16,name,r,sm,st,lo in sorted(
        rows, reverse=True
    ):
        print(
            f"{name:35} "
            f"{f4:9.3f} {f16:9.3f} "
            f"{f4/f16:7.3f}x {r:5d} "
            f"{sm/1024:6.1f}K {st:6d} {lo:6d}"
        )
