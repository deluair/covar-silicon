#!/usr/bin/env bash
set -euo pipefail

# Full rebuild & regeneration pipeline: rebuilds data/processed/covar_input.bin,
# pins it in data/manifest.json, compiles all 3 native binaries, runs interleaved
# multi-trial benchmarks, regenerates charts, and executes the non-mutating verify.sh gate.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/6] Verify Pinned Raw Primary Datasets ==="
python3 -c 'import sys; sys.path.insert(0, "scripts"); import fetch_data; sys.exit(fetch_data.do_verify(check_processed=False))'

echo "=== [2/6] Rebuild Processed Binary Input & Pin in data/manifest.json ==="
python3 src/prepare_data.py
python3 scripts/fetch_data.py --pin-processed

echo "=== [3/6] Build All Three Native Binaries (Scalar C, Kernel-Matched NEON-C, Raw ARM64+NEON) ==="
mkdir -p dist results
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror src/covar_c.c -lm -o dist/covar_c
clang -O3 -mcpu=native -Wall -Wextra -Werror src/covar_c_simd.c -lm -o dist/covar_c_simd
python3 src/build_arm64.py

echo "=== [4/6] Record SHA-256 Digests for All 3 Binaries ==="
shasum -a 256 dist/covar_arm64 dist/covar_c dist/covar_c_simd | tee results/binary_sha256.txt

echo "=== [5/6] Run Interleaved Multi-Trial Benchmarks & Regenerate Charts ==="
python3 scripts/run_benchmark.py
python3 scripts/generate_charts.py

echo "=== [6/6] Run Non-Mutating Verification Gate ==="
./scripts/verify.sh
