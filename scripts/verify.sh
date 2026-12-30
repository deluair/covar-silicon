#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

# Read-only, non-mutating verification gate for shipped binaries, data, and receipts.
# To rebuild binaries, re-run benchmarks, or regenerate charts, run: ./scripts/regenerate.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT

echo "=== [1/7] Strict Zero-Workflow Check (\$0.00 Rule) ==="
if [ -d ".github" ]; then
    echo "FAIL: .github directory exists; zero hosted workflows allowed." >&2
    exit 1
fi
echo "OK: Zero .github/workflows"

echo "=== [2/7] Read-Only Fail-Closed Primary + Processed Data Manifest Check ==="
python3 scripts/fetch_data.py --verify

echo "=== [3/7] Verify Shipped Binary SHA-256 Digests (Non-Mutating) ==="
shasum -a 256 -c results/binary_sha256.txt

echo "=== [4/7] Shipped ARM64 Binary Hygiene, Zero Imports, Codesign & Disassembly Audit ==="
ARM_BYTES=$(stat -f%z dist/covar_arm64)
if [ "$ARM_BYTES" -gt 65536 ]; then
    echo "FAIL: dist/covar_arm64 size ($ARM_BYTES B) exceeds 65,536 B" >&2
    exit 1
fi
NM_OUT="$(nm -u dist/covar_arm64 2>&1)"
if [ -n "$NM_OUT" ]; then
    echo "FAIL: nm -u non-empty: $NM_OUT" >&2
    exit 1
fi
OTOOL_LIBS="$(otool -L dist/covar_arm64 | tail -n +2 | tr -d '[:space:]')"
if [ -n "$OTOOL_LIBS" ]; then
    echo "FAIL: otool -L lists dynamic libraries: $OTOOL_LIBS" >&2
    exit 1
fi
codesign -vvv dist/covar_arm64

# Capture objdump output first so an objdump failure ALWAYS aborts under set -euo pipefail
DIS_FILE="$TMPD/covar_arm64.dis"
objdump -d dist/covar_arm64 > "$DIS_FILE"
python3 - "$DIS_FILE" "$ARM_BYTES" <<'PY'
import re, sys
from pathlib import Path

dis = Path(sys.argv[1]).read_text(encoding="utf-8")
arm_bytes = int(sys.argv[2])
insns = [ln for ln in dis.splitlines() if re.match(r"^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+", ln)]
if len(insns) < 500:
    raise SystemExit(f"FAIL: disassembly too short ({len(insns)} insns)")
bad_x18 = [ln for ln in insns if re.search(r"\b[xw]18\b", ln)]
bad_udf = [ln for ln in insns if re.search(r"\budf\b|<unknown>", ln)]
bad_sp_xzr = [
    ln for ln in insns
    if re.search(r"\[[xw]zr\b", ln)
    or re.search(r"\b(ldr|str|ldp|stp)\s+sp\b", ln)
    or re.search(r"\b(and|orr|eor|mul|udiv|sdiv|lsl|lsr|asr|br|blr)\s+.*\bsp\b", ln)
]
if bad_x18:
    raise SystemExit(f"FAIL: x18/w18 found ({len(bad_x18)}): {bad_x18[:3]}")
if bad_udf:
    raise SystemExit(f"FAIL: udf/<unknown> found ({len(bad_udf)}): {bad_udf[:3]}")
if bad_sp_xzr:
    raise SystemExit(f"FAIL: suspicious SP/XZR use ({len(bad_sp_xzr)}): {bad_sp_xzr[:3]}")

neon_arith = sum(1 for ln in insns if re.search(r"\.(2d|16b|4s|2s|8b|8h|4h)\b|\bv\d+\.", ln))
neon_q = sum(1 for ln in insns if re.search(r"\bq\d+\b", ln))
neon_tot = sum(1 for ln in insns if re.search(r"\.(2d|16b|4s|2s|8b|8h|4h)\b|\bv\d+\.|\bq\d+\b", ln))
print(
    f"OK: dist/covar_arm64 ({arm_bytes:,} B <= 65,536 B), {len(insns)} insns, "
    f"{neon_tot} NEON ({neon_arith} vector arith + {neon_q} Q-ld/st), "
    f"0 dylibs, valid codesign, 0 x18, 0 udf/<unknown>, 0 sp/xzr issues"
)
PY

echo "=== [5/7] Live Fresh Execution Parity Check (Isolated Temp Dir, Non-Mutating) ==="
./dist/covar_arm64 data/processed/covar_input.bin "$TMPD/out_arm64.bin"
./dist/covar_c_simd data/processed/covar_input.bin "$TMPD/out_c_simd.bin"
./dist/covar_c data/processed/covar_input.bin "$TMPD/out_c.bin"

python3 - "$TMPD" <<'PY'
import json, sys
from pathlib import Path
import numpy as np

tmpd = Path(sys.argv[1])
meta = json.loads(Path("data/processed/dataset_meta.json").read_text(encoding="utf-8"))
a_arm = np.frombuffer((tmpd / "out_arm64.bin").read_bytes(), dtype="<f8", offset=80)
a_simd = np.frombuffer((tmpd / "out_c_simd.bin").read_bytes(), dtype="<f8", offset=80)
a_c = np.frombuffer((tmpd / "out_c.bin").read_bytes(), dtype="<f8", offset=80)
a_ship = np.frombuffer(Path("results/out_arm64.bin").read_bytes(), dtype="<f8", offset=80)

diff_arm_simd = float(np.max(np.abs(a_arm - a_simd)))
diff_arm_c = float(np.max(np.abs(a_arm - a_c)))
diff_arm_ship = float(np.max(np.abs(a_arm - a_ship)))

assert diff_arm_simd < 1e-8, f"Fresh ARM64 vs NEON-C max diff {diff_arm_simd:.3e} >= 1e-8"
assert diff_arm_c < 1e-8, f"Fresh ARM64 vs Scalar-C max diff {diff_arm_c:.3e} >= 1e-8"
assert diff_arm_ship == 0.0, f"Fresh ARM64 payload differs from shipped results/out_arm64.bin ({diff_arm_ship:.3e})"

T, P, S, B, N, K, M = int(meta["T"]), int(meta["P"]), int(meta["S"]), int(meta["B"]), int(meta["N"]), int(meta["K_topos"]), int(meta["M_scen"])
off_rd = S * (3 * P + 2 * (P + 1) + 4 * T + 2 * B) + 2 * N + 4 * K * M
max_rd = int(np.max(a_arm[off_rd : off_rd + K * M]))
assert max_rd < 500, f"Eisenberg-Noe hit cap: max_rounds={max_rd}"

print(
    f"OK: Fresh parity verified across all {len(a_arm):,} f64 outputs: "
    f"ARM-vs-SIMD={diff_arm_simd:.3e}, ARM-vs-C={diff_arm_c:.3e}, "
    f"ARM-vs-shipped={diff_arm_ship:.3e}, max_EN_rounds={max_rd} (< 500)"
)
PY

echo "=== [6/7] Verify Shipped Receipts Match Binary Digests ==="
python3 - <<'PY'
import hashlib, json
from pathlib import Path

receipts = json.loads(Path("results/benchmark_receipts.json").read_text(encoding="utf-8"))
for key in ("covar_c", "covar_c_simd", "covar_arm64"):
    entry = receipts["benchmarks"][key]
    p = Path(entry["binary"])
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha == entry["sha256"], f"Receipt sha256 mismatch for {key}: {sha} != {entry['sha256']}"
    assert p.stat().st_size == entry["bytes"], f"Receipt size mismatch for {key}"
print("OK: results/benchmark_receipts.json matches all 3 shipped binary digests and sizes")
PY

echo "=== [7/7] Run Full Pytest Suite ==="
python3 -m pytest -v

echo "=== ALL NON-MUTATING VERIFICATION GATES PASSED ==="
