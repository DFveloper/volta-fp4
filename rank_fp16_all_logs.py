import re
import csv
from pathlib import Path
from collections import defaultdict

ROOT = Path.home() / "volta-fp4"
OUT = ROOT / "fp16-full-ranking"
OUT.mkdir(exist_ok=True)

results = defaultdict(list)
unparsed = []

filename_re = re.compile(
    r"result_m?(\d+)(?:_s(\d+))?\.log$"
)

fp16_re = re.compile(
    r"^\s*FP16\s*:.*?([\d.]+)\s*TFLOP(?:S|/s)",
    re.I | re.M
)

fp4_re = re.compile(
    r"^\s*NVFP4\s*:.*?([\d.]+)\s*TFLOP(?:S|/s)",
    re.I | re.M
)

for p in sorted(ROOT.rglob("result_*.log")):
    match = filename_re.fullmatch(p.name)
    if not match:
        continue

    M = int(match[1])
    split = int(match[2]) if match[2] else None

    s = p.read_text(errors="replace")

    fp16 = fp16_re.findall(s)
    fp4 = fp4_re.findall(s)

    if not fp16:
        unparsed.append(str(p))
        continue

    for value in fp16:
        results[M].append({
            "M": M,
            "FP16_TFLOPS": float(value),
            "FP4_TFLOPS": float(fp4[0]) if fp4 else None,
            "split": split,
            "setting": p.parent.name,
            "directory": str(p.parent),
            "log": str(p),
        })

all_rows = []
best_rows = []

for M, rows in sorted(results.items()):
    rows.sort(
        key=lambda x: x["FP16_TFLOPS"],
        reverse=True
    )

    all_rows.extend(rows)
    best_rows.append(rows[0])

    print(f"\n===== M={M} | {len(rows)} results =====")

    for i, row in enumerate(rows[:10], 1):
        print(
            f"{i:2d}. "
            f"{row['FP16_TFLOPS']:9.3f} TFLOPS "
            f"split={str(row['split']):>4} "
            f"{row['setting']}"
        )
        print(f"    {row['log']}")

print("\n===== BEST FP16 PER M =====")

for row in best_rows:
    print(
        f"M={row['M']:5d} "
        f"{row['FP16_TFLOPS']:9.3f} TFLOPS "
        f"split={str(row['split']):>4} "
        f"{row['setting']}"
    )
    print(f"    {row['log']}")

fields = [
    "M", "FP16_TFLOPS", "FP4_TFLOPS",
    "split", "setting", "directory", "log"
]

for name, rows in [
    ("all.csv", all_rows),
    ("best.csv", best_rows),
]:
    with (OUT / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

(OUT / "unparsed.txt").write_text(
    "\n".join(unparsed)
)

print(f"\nParsed: {len(all_rows)}")
print(f"Unparsed: {len(unparsed)}")
print(f"Saved: {OUT}")
