#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/7] Strict Zero-Workflow Check (\$0.00 Rule) ==="
if [ -d ".github" ]; then
    echo "FAIL: .github directory exists; zero hosted workflows allowed." >&2
    exit 1
fi
echo "OK: Zero .github/workflows"

echo "=== [2/7] Read-Only Fail-Closed Primary Data Manifest Check ==="
python3 scripts/fetch_data.py --verify

echo "=== [3/7] Build All Three Native Binaries (Scalar C, Fair NEON-C, Raw ARM64+NEON) ==="
mkdir -p dist results
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror src/covar_c.c -lm -o dist/covar_c
clang -O3 -mcpu=native -Wall -Wextra -Werror src/covar_c_simd.c -lm -o dist/covar_c_simd
python3 src/build_arm64.py

echo "=== [4/7] ARM64 Binary Hygiene, Zero Imports, Codesign & Disassembly Audit ==="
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
if objdump -d dist/covar_arm64 | grep -E '\b[xw]18\b|\budf\b|<unknown>'; then
    echo "FAIL: Forbidden x18, udf, or <unknown> found in ARM64 disassembly" >&2
    exit 1
fi
echo "OK: dist/covar_arm64 ($ARM_BYTES B <= 65,536 B), 0 libc/libm imports, valid codesign, clean disassembly"

echo "=== [5/7] Record SHA-256 Digests for All 3 Binaries ==="
shasum -a 256 dist/covar_arm64 dist/covar_c dist/covar_c_simd | tee results/binary_sha256.txt

echo "=== [6/7] Run Benchmark Receipts & Visuals Check ==="
if [ ! -f "data/processed/covar_input.bin" ]; then
    python3 src/prepare_data.py
fi
if [ "${COVAR_REBENCH:-0}" = "1" ] || [ ! -f "results/benchmark_receipts.json" ]; then
    python3 scripts/run_benchmark.py
    python3 scripts/generate_charts.py
else
    # Always verify fresh execution parity of all 3 binaries on the canonical input
    ./dist/covar_arm64 data/processed/covar_input.bin results/out_arm64.bin
    ./dist/covar_c_simd data/processed/covar_input.bin results/out_c_simd.bin
    ./dist/covar_c data/processed/covar_input.bin results/out_c.bin
fi

echo "=== [7/7] Run Full Pytest Suite ==="
pytest -v

echo "=== ALL VERIFICATION GATES PASSED ==="
