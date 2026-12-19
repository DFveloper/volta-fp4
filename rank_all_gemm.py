import re
import csv
from pathlib import Path
from collections import defaultdict

root = Path.home() / "volta-fp4"
groups = defaultdict(list)
rows = []
unparsed = []

shape_re = re.compile(
    r"M\s*=\s*(\d+)\s+N\s*=\s*(\d+)\s+K\s*=\s*(\d+)"
)

perf_re = re.compile(
    r"^\s*(FP16|NVFP4|cuBLAS)\s*:\s*"
    r"([\d.]+)\s*ms\s*\|\s*"
    r"([\d.]+)\s*TFLOPS",
    re.M | re.I
)

for p in sorted(root.rglob("result_*.log")):
    s = p.read_text(errors="replace")
    shape = shape_re.search(s)

    if not shape:
        unparsed.append(str(p))
        continue

    M, N, K = map(int, shape.groups())

    split = re.search(r"Split-K:\s*(\d+)", s)
    l2 = re.search(r"Relative L2:\s*(\S+)", s)
    err = re.search(r"Max error:\s*(\S+)", s)

    for method, ms, tf in perf_re.findall(s):
        method = method.upper()

        row = {
            "M": M,
            "N": N,
            "K": K,
            "method": method,
            "TFLOPS": float(tf),
            "latency_us": float(ms) * 1000,
            "split_k": int(split[1]) if split else None,
            "relative_l2": l2[1] if l2 else None,
            "max_error": err[1] if err else None,
            "family": p.relative_to(root).parts[0],
            "setting": p.parent.name,
            "log": str(p),
        }

        rows.append(row)
        groups[M, N, K, method].append(row)

best = []

for key, group in sorted(groups.items()):
    group.sort(
        key=lambda x: x["TFLOPS"],
        reverse=True
    )

    best.append(group[0])

    M, N, K, method = key

    print(f"\n===== {M}x{N}x{K} | {method} =====")

    for i, r in enumerate(group[:5], 1):
        print(
            f"{i:2d}. {r['TFLOPS']:9.3f} T "
            f"{r['latency_us']:10.3f} us "
            f"split={str(r['split_k']):>4} "
            f"{r['family']}/{r['setting']}"
        )

print("\n===== BEST PER SHAPE AND METHOD =====")

for r in best:
    print(
        f"M={r['M']:5d} N={r['N']:5d} K={r['K']:5d} "
        f"{r['method']:7s} "
        f"{r['TFLOPS']:9.3f} T "
        f"{r['latency_us']:10.3f} us "
        f"split={str(r['split_k']):>4}"
    )
    print(f"    {r['log']}")

out = root / "gemm-unified-ranking"
out.mkdir(exist_ok=True)

if rows:
    for name, data in [
        ("all.csv", rows),
        ("best.csv", best),
    ]:
        with (out / name).open("w") as f:
            w = csv.DictWriter(
                f, fieldnames=list(rows[0])
            )
            w.writeheader()
            w.writerows(data)

(out / "unparsed.txt").write_text(
    "\n".join(unparsed)
)

print(f"\nMeasurements: {len(rows)}")
print(f"Saved: {out}")
