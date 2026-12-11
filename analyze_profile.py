import csv
import sys

path = sys.argv[1] if len(sys.argv) > 1 \
    else "profile_raw.csv"

with open(path, newline="") as f:
    for line in f:
        if line.startswith('"ID",'):
            reader = csv.DictReader([line, *f])
            break
    else:
        raise RuntimeError("CSV header not found")

    rows = [
        r for r in reader
        if str(r.get("ID", "")).isdigit()
    ]

if not rows:
    raise RuntimeError("No kernel data found")

for row in rows:

    def val(key):
        try:
            return float(
                row[key].replace(",", "")
            )
        except (KeyError, ValueError, AttributeError):
            return None

    print("\nKERNEL:", row["Kernel Name"])

    stalls = []

    prefix = "smsp__average_warps_issue_stalled_"
    suffix = "_per_issue_active.ratio"

    for key in row:
        if key.startswith(prefix) and key.endswith(suffix):
            name = key[len(prefix):-len(suffix)]
            v = val(key)
            if v is not None:
                stalls.append((name, v))

    total = sum(v for _, v in stalls)

    print("\n=== WARP STATES ===")

    for name, v in sorted(
        stalls, key=lambda x: -x[1]
    ):
        pct = 100*v/max(total, 1e-12)

        print(
            f"{name:24s} "
            f"{v:10.4f} "
            f"{pct:7.2f}%"
        )

    print("\n=== SHARED MEMORY ===")

    for op in ("ld", "st"):
        conflicts = val(
            "l1tex__data_bank_conflicts_"
            f"pipe_lsu_mem_shared_op_{op}.sum"
        )

        wavefronts = val(
            "l1tex__data_pipe_lsu_wavefronts_"
            f"mem_shared_op_{op}.sum"
        )

        instructions = val(
            f"smsp__sass_inst_executed_op_shared_{op}.sum"
        )

        print(f"\nOperation: {op}")
        print("  Conflicts:   ", conflicts)
        print("  Wavefronts:  ", wavefronts)
        print("  Instructions:", instructions)

        if instructions and wavefronts is not None:
            print(
                "  Wavefronts/inst:",
                wavefronts/instructions
            )

        if instructions and conflicts is not None:
            print(
                "  Conflicts/inst:",
                conflicts/instructions
            )

    print("\n=== PIPELINE UTILIZATION ===")

    for key in row:
        if (
            key.startswith((
                "sm__inst_executed_pipe_",
                "sm__pipe_",
                "sm__mio",
                "l1tex__data_bank_reads",
                "l1tex__data_bank_writes"
            ))
            and key.endswith(
                ".avg.pct_of_peak_sustained_active"
            )
        ):
            v = val(key)

            if v is not None:
                print(f"{key:65s} {v:8.3f}%")

    print("\n=== MEMORY ===")

    for op in ("ld", "st"):
        v = val(
            "smsp__sass_average_data_bytes_"
            f"per_sector_mem_global_op_{op}.ratio"
        )

        print(f"Global {op} bytes/sector:", v)

    print("\n=== SCHEDULER ===")

    for key in (
        "smsp__warps_active.avg.per_cycle_active",
        "smsp__warps_eligible.avg.per_cycle_active",
        "smsp__issue_active.avg.per_cycle_active",
        "smsp__average_warp_latency_per_inst_issued.ratio"
    ):
        print(key, val(key))
