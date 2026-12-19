from pathlib import Path
import re
import struct

LUT = [0,104,112,116,120,122,124,126]

def encode(c):
    c &= 127
    if c == 127:
        return 0
    if c < 8:
        return LUT[c]
    return c + 120

def half(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]

def bits(value):
    return struct.unpack("<H", struct.pack("<e", value))[0]

# Exhaustive bitwise verification.
for c in range(256):
    x = c & 127
    x = 0 if x == 127 else x

    expected = bits(half(x << 7) * 32768)
    actual = encode(c) << 7

    assert expected == actual, (c, expected, actual)

print("All 256 scale codes: BITWISE PASS")

for mode in ["kmajor", "r2p"]:

    iterator = f"nvfp4_iterator_{mode}"
    kernel = f"cutlass_fp4_{mode}_sm70"
    bench = f"bench_cutlass_fp4_{mode}"

    s = Path(iterator + ".cuh").read_text()

    s, count = re.subn(
        r"uint32_t\s+fold_scale\s*\("
        r"uint32_t\s+code\s*\)\s*\{[^{}]*\}",
        """uint32_t fold_scale(uint32_t code) {
    return code * 0x00800080u;
}""",
        s
    )

    assert count == 1, (mode, count)

    Path(iterator + "_prefold.cuh").write_text(s)

    s = Path(kernel + ".cuh").read_text()
    assert s.count(f'"{iterator}.cuh"') == 1

    s = s.replace(
        f'"{iterator}.cuh"',
        f'"{iterator}_prefold.cuh"'
    )

    Path(kernel + "_prefold.cuh").write_text(s)

    s = Path(bench + ".cu").read_text()

    s = s.replace(
        f'"{kernel}.cuh"',
        f'"{kernel}_prefold.cuh"'
    )

    # Modify packed scale storage only.
    # Do not modify the FP16 reference values.
    s, count = re.subn(
        r"(\bscales\s*\[[^;\]]+\]\s*=\s*)"
        r"uint8_t\s*\(\s*code\s*\)",
        r"\g<1>uint8_t("
        r"code == 127u ? 0u : "
        r"code < 8u ? "
        r"((0x7e7c7a7874706800ULL >> (code*8)) & 255u)"
        r" : code + 120u)",
        s
    )

    assert count == 1, (mode, count)

    Path(bench + "_prefold.cu").write_text(s)

    print("Generated:", mode)
