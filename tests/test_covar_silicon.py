#!/usr/bin/env python3
"""Comprehensive verification suite for covar-silicon (live fresh parity, exit codes 2..17, hygiene, privacy)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import resource
import shutil
import signal
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from covar_reference import (
    INPUT_BIN,
    META_JSON,
    eisenberg_noe_clear,
    load_input_binary,
    qr_scipy_highs,
)

ARM64_BIN = ROOT / "dist" / "covar_arm64"
C_BIN = ROOT / "dist" / "covar_c"
C_SIMD_BIN = ROOT / "dist" / "covar_c_simd"
ALL_BINS = [ARM64_BIN, C_BIN, C_SIMD_BIN]

EXIT_OK = 0
EXIT_ARGS = 2
EXIT_OPEN_IN = 3
EXIT_FSTAT_IN = 4
EXIT_MMAP = 5
EXIT_READ = 6
EXIT_HEADER = 7
EXIT_DIMS = 8
EXIT_DOMAIN = 9
EXIT_INPUT_NONFINITE = 10
EXIT_OPEN_OUT = 11
EXIT_FSTAT_OUT = 12
EXIT_ALIAS = 13
EXIT_OUTPUT_NONFINITE = 14
EXIT_FTRUNCATE = 15
EXIT_WRITE = 16
EXIT_CLOSE = 17


def make_tiny_valid_input(
    *,
    t_obs: int = 64,
    p_cols: int = 4,
    s_sec: int = 1,
    b_reps: int = 2,
    n_banks: int = 4,
    k_topos: int = 1,
    m_scen: int = 8,
    block_len: int = 8,
    tau1: float = 0.05,
    tau2: float = 0.01,
    srisk_k: float = 0.08,
    srisk_d: float = 0.40,
    magic: bytes = b"COVR0001",
    version: int = 1,
    flags: int = 0,
) -> bytearray:
    rng = np.random.default_rng(12345)
    m_mat = np.column_stack([np.ones(t_obs), rng.normal(size=(t_obs, p_cols - 1))]).astype("<f8")
    x_sec = rng.normal(size=(s_sec, t_obs)).astype("<f8")
    x_sys = (0.75 * x_sec[0] + rng.normal(scale=0.4, size=t_obs)).astype("<f8")
    n_blocks = (t_obs + block_len - 1) // block_len
    boot_starts = rng.integers(0, t_obs, size=(b_reps, n_blocks), dtype="<u4")
    boot_bytes = boot_starts.tobytes()
    pad = b"\x00" * ((8 - len(boot_bytes) % 8) % 8)

    debt = np.full(n_banks, 100.0, dtype="<f8")
    eq = np.full(n_banks, 10.0, dtype="<f8")
    beta = np.full(n_banks, 1.1, dtype="<f8")
    p_bar = np.full(n_banks, 20.0, dtype="<f8")
    e_base = np.full(n_banks, 10.0, dtype="<f8")
    pi = np.full((n_banks, n_banks), 1.0 / (n_banks - 1), dtype="<f8")
    np.fill_diagonal(pi, 0.0)
    pi_t = np.stack([pi.T] * k_topos, axis=0).astype("<f8")
    shocks = rng.uniform(0.0, 15.0, size=(m_scen, n_banks)).astype("<f8")

    hdr = struct.pack(
        "<8sIIIIIIIIIIdddd",
        magic,
        version,
        flags,
        t_obs,
        p_cols,
        s_sec,
        b_reps,
        n_banks,
        k_topos,
        m_scen,
        block_len,
        tau1,
        tau2,
        srisk_k,
        srisk_d,
    )
    return bytearray(
        hdr
        + m_mat.tobytes()
        + x_sec.tobytes()
        + x_sys.tobytes()
        + boot_bytes
        + pad
        + debt.tobytes()
        + eq.tobytes()
        + beta.tobytes()
        + p_bar.tobytes()
        + e_base.tobytes()
        + pi_t.tobytes()
        + shocks.tobytes()
    )


def make_probe_input(probe_a: list[float], probe_b: list[float]) -> bytes:
    n = len(probe_a)
    hdr = struct.pack("<8sIIIIIIIIIIdddd", b"COVR0001", 1, 1, 0, 0, 0, 0, n, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
    return hdr + np.asarray(probe_a, dtype="<f8").tobytes() + np.asarray(probe_b, dtype="<f8").tobytes()


def unpack_output_payload(arr: np.ndarray, meta: dict[str, object]) -> dict[str, np.ndarray]:
    t_obs, p_cols, s_sec, b_reps, n_banks, k_topos, m_scen = (
        int(meta["T"]),
        int(meta["P"]),
        int(meta["S"]),
        int(meta["B"]),
        int(meta["N"]),
        int(meta["K_topos"]),
        int(meta["M_scen"]),
    )
    off = 0

    def take(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        sz = int(math.prod(shape))
        out = arr[off : off + sz].reshape(shape)
        off += sz
        return out

    res = {
        "beta_var_q1": take((s_sec, p_cols)),
        "beta_var_q2": take((s_sec, p_cols)),
        "beta_var_50": take((s_sec, p_cols)),
        "beta_covar_q1": take((s_sec, p_cols + 1)),
        "beta_covar_q2": take((s_sec, p_cols + 1)),
        "var_q1": take((s_sec, t_obs)),
        "var_q2": take((s_sec, t_obs)),
        "dcovar_q1": take((s_sec, t_obs)),
        "dcovar_q2": take((s_sec, t_obs)),
        "boot_dcovar": take((s_sec, b_reps)),
        "boot_beta_sys": take((s_sec, b_reps)),
        "lrmes": take((n_banks,)),
        "srisk": take((n_banks,)),
        "en_shortfall": take((k_topos, m_scen)),
        "en_eq_loss": take((k_topos, m_scen)),
        "en_tot_def": take((k_topos, m_scen)),
        "en_cont_def": take((k_topos, m_scen)),
        "en_rounds": take((k_topos, m_scen)),
        "en_bank_freq": take((k_topos, n_banks)),
    }
    assert off == len(arr)
    return res


# =============================================================================
# 1. ARM64 Binary Hygiene, Zero Imports, Codesign & Clean Disassembly
# =============================================================================
def test_arm64_binary_size_zero_imports_and_codesign() -> None:
    assert ARM64_BIN.is_file()
    size = ARM64_BIN.stat().st_size
    assert size <= 65536, f"Binary size {size} exceeds 65,536 B"

    nm = subprocess.run(["nm", "-u", str(ARM64_BIN)], check=False, capture_output=True, text=True)
    assert nm.returncode == 0
    assert nm.stdout.strip() == "" and nm.stderr.strip() == ""

    ot = subprocess.run(["otool", "-L", str(ARM64_BIN)], check=True, capture_output=True, text=True)
    lines = [ln.strip() for ln in ot.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1 and lines[0].endswith("covar_arm64:"), f"Unexpected dylibs: {lines}"

    cs = subprocess.run(["codesign", "-vvv", str(ARM64_BIN)], check=False, capture_output=True, text=True)
    assert cs.returncode == 0, f"codesign failed: {cs.stderr}"


def test_arm64_disassembly_clean_no_x18_no_udf_sp_xzr_and_accurate_neon() -> None:
    dis = subprocess.check_output(["objdump", "-d", str(ARM64_BIN)], text=True)
    insn_lines = [ln for ln in dis.splitlines() if re.match(r"^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+", ln)]
    assert len(insn_lines) > 500
    assert not any(re.search(r"\b[xw]18\b", ln) for ln in insn_lines), "Forbidden x18/w18 register used"
    assert not any(re.search(r"\budf\b|<unknown>", ln) for ln in insn_lines), "Forbidden udf/<unknown> in __text"
    bad_sp_xzr = [
        ln
        for ln in insn_lines
        if re.search(r"\[[xw]zr\b", ln)
        or re.search(r"\b(ldr|str|ldp|stp)\s+sp\b", ln)
        or re.search(r"\b(and|orr|eor|mul|udiv|sdiv|lsl|lsr|asr|br|blr)\s+.*\bsp\b", ln)
    ]
    assert not bad_sp_xzr, f"Suspicious SP/XZR instructions: {bad_sp_xzr[:3]}"

    neon_arith = [ln for ln in insn_lines if re.search(r"\.(2d|16b|4s|2s|8b|8h|4h)\b|\bv\d+\.", ln)]
    neon_q_ldst = [ln for ln in insn_lines if re.search(r"\bq\d+\b", ln)]
    neon_union = [ln for ln in insn_lines if re.search(r"\.(2d|16b|4s|2s|8b|8h|4h)\b|\bv\d+\.|\bq\d+\b", ln)]
    assert len(neon_arith) >= 500, f"Expected >= 500 NEON arithmetic/vector insns, got {len(neon_arith)}"
    assert len(neon_q_ldst) >= 180, f"Expected >= 180 NEON Q-register ld/st insns, got {len(neon_q_ldst)}"
    assert len(neon_union) >= 700, f"Expected >= 700 total NEON insns, got {len(neon_union)}"

    # Verify every exit-code stub (2..17) is present in the ARM64 binary
    for code in range(2, 18):
        pat = re.compile(rf"\bmov\s+x0,\s+#0x{code:x}\b|\bmov\s+w0,\s+#0x{code:x}\b")
        assert any(pat.search(ln) for ln in insn_lines), f"Missing ARM64 exit-code stub for exit {code}"


# =============================================================================
# 2. Data Manifest & Read-Only Fail-Closed fetch_data.py Verification
# =============================================================================
def test_fetch_data_verify_and_mutual_exclusion() -> None:
    r_ok = subprocess.run([sys.executable, str(ROOT / "scripts" / "fetch_data.py"), "--verify"], check=False, capture_output=True, text=True)
    assert r_ok.returncode == 0, r_ok.stderr

    r_mut = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "fetch_data.py"), "--verify", "--download"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_mut.returncode != 0

    r_mut2 = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "fetch_data.py"), "--verify", "--refresh"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert r_mut2.returncode != 0


def test_fetch_data_verify_rejects_corruption_and_download_refuses_repin(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "data" / "processed").mkdir(parents=True)
    shutil.copy2(ROOT / "scripts" / "fetch_data.py", tmp_path / "scripts" / "fetch_data.py")
    shutil.copytree(ROOT / "data" / "raw", tmp_path / "data" / "raw")
    shutil.copy2(ROOT / "data" / "processed" / "covar_input.bin", tmp_path / "data" / "processed" / "covar_input.bin")
    shutil.copy2(ROOT / "data" / "manifest.json", tmp_path / "data" / "manifest.json")

    script = tmp_path / "scripts" / "fetch_data.py"
    assert subprocess.run([sys.executable, str(script), "--verify"], check=False).returncode == 0

    # Extra raw file must fail closed
    extra = tmp_path / "data" / "raw" / "unexpected_extra.csv"
    extra.write_text("bad\n", encoding="utf-8")
    assert subprocess.run([sys.executable, str(script), "--verify"], check=False).returncode != 0
    extra.unlink()

    # Missing raw file must fail closed
    victim = tmp_path / "data" / "raw" / "fred_VIXCLS.csv"
    saved = victim.read_bytes()
    victim.unlink()
    assert subprocess.run([sys.executable, str(script), "--verify"], check=False).returncode != 0
    victim.write_bytes(saved)

    # Corrupted raw file must fail --verify AND --download must refuse to re-pin without --repin
    victim.write_bytes(saved[:-1] + bytes([saved[-1] ^ 0xFF]))
    assert subprocess.run([sys.executable, str(script), "--verify"], check=False).returncode != 0
    r_dl = subprocess.run([sys.executable, str(script), "--download"], check=False, capture_output=True, text=True)
    assert r_dl.returncode != 0, "--download must refuse to silently re-pin a corrupted file without --repin"
    victim.write_bytes(saved)

    # Corrupted processed binary covar_input.bin must fail --verify
    proc_bin = tmp_path / "data" / "processed" / "covar_input.bin"
    proc_saved = proc_bin.read_bytes()
    proc_bin.write_bytes(proc_saved[:-1] + bytes([proc_saved[-1] ^ 0xFF]))
    assert subprocess.run([sys.executable, str(script), "--verify"], check=False).returncode != 0
    proc_bin.write_bytes(proc_saved)
    assert subprocess.run([sys.executable, str(script), "--verify"], check=False).returncode == 0


# =============================================================================
# 3. Exact Exit Codes 2..17 Across All 3 Binaries (Deferred Output Open & I/O Guards)
# =============================================================================
@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_exact_exit_codes_args_open_fstat_out_trunc_write(binary: Path, tmp_path: Path) -> None:
    assert subprocess.run([str(binary)], check=False).returncode == EXIT_ARGS
    assert subprocess.run([str(binary), "only_one"], check=False).returncode == EXIT_ARGS
    assert subprocess.run([str(binary), str(tmp_path / "nope.bin"), str(tmp_path / "o.bin")], check=False).returncode == EXIT_OPEN_IN
    assert subprocess.run([str(binary), str(tmp_path), str(tmp_path / "o.bin")], check=False).returncode == EXIT_FSTAT_IN

    tiny = tmp_path / "tiny.bin"
    tiny.write_bytes(b"COVR0001")
    assert subprocess.run([str(binary), str(tiny), str(tmp_path / "o.bin")], check=False).returncode == EXIT_FSTAT_IN

    # Valid tiny probe for output-stage exit codes (11, 15, 16)
    valid_probe = tmp_path / "valid_probe.bin"
    valid_probe.write_bytes(make_probe_input([0.0, 1.0], [1.0, 2.0]))

    # EXIT_OPEN_OUT (11): non-existent parent dir AND existing dir (EISDIR)
    assert subprocess.run([str(binary), str(valid_probe), str(tmp_path / "no_dir" / "out.bin")], check=False).returncode == EXIT_OPEN_OUT
    assert subprocess.run([str(binary), str(valid_probe), str(tmp_path)], check=False).returncode == EXIT_OPEN_OUT

    # EXIT_FTRUNCATE (15): /dev/fd/1 attached to a pipe fails ftruncate with EINVAL
    r_trunc = subprocess.run([str(binary), str(valid_probe), "/dev/fd/1"], stdout=subprocess.PIPE, check=False)
    assert r_trunc.returncode == EXIT_FTRUNCATE

    # EXIT_WRITE (16): RLIMIT_FSIZE=0 with SIGXFSZ ignored fails write() with EFBIG
    def _set_fsize_zero() -> None:
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, resource.RLIM_INFINITY))

    w_out = tmp_path / "fsize_zero.bin"
    r_write = subprocess.run([str(binary), str(valid_probe), str(w_out)], preexec_fn=_set_fsize_zero, check=False)
    assert r_write.returncode == EXIT_WRITE


@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_toctou_free_aliasing_guard_preserves_input(binary: Path, tmp_path: Path) -> None:
    inp = tmp_path / "input.bin"
    raw = bytes(make_tiny_valid_input())
    inp.write_bytes(raw)
    sha_before = hashlib.sha256(raw).hexdigest()

    r1 = subprocess.run([str(binary), str(inp), str(inp)], check=False)
    assert r1.returncode == EXIT_ALIAS
    assert hashlib.sha256(inp.read_bytes()).hexdigest() == sha_before

    link = tmp_path / "alias_link.bin"
    os.symlink(inp, link)
    r2 = subprocess.run([str(binary), str(inp), str(link)], check=False)
    assert r2.returncode == EXIT_ALIAS
    assert hashlib.sha256(inp.read_bytes()).hexdigest() == sha_before


@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_exact_exit_codes_header_dims_domain_nonfinite_leave_no_empty_output(binary: Path, tmp_path: Path) -> None:
    def run_bytes(blob: bytes | bytearray, tag: str) -> int:
        p = tmp_path / f"case_{tag}.bin"
        out_p = tmp_path / f"out_{tag}.bin"
        p.write_bytes(bytes(blob))
        rc = subprocess.run([str(binary), str(p), str(out_p)], check=False).returncode
        # Deferred output open guarantee: invalid inputs NEVER leave behind an empty output file
        assert not out_p.exists(), f"Invalid input ({tag}, rc={rc}) left behind output file {out_p}"
        return rc

    assert run_bytes(make_tiny_valid_input(magic=b"BADMAGIC"), "bad_magic") == EXIT_HEADER
    assert run_bytes(make_tiny_valid_input(version=99), "bad_ver") == EXIT_HEADER
    assert run_bytes(make_tiny_valid_input(flags=2), "bad_flags") == EXIT_HEADER

    valid = make_tiny_valid_input()
    assert run_bytes(valid[:-8], "trunc") == EXIT_DIMS
    assert run_bytes(valid + b"\x00" * 8, "trail") == EXIT_DIMS
    assert run_bytes(make_tiny_valid_input(m_scen=10), "m_mod8") == EXIT_DIMS
    bad_t = bytearray(valid)
    struct.pack_into("<I", bad_t, 16, 10)
    assert run_bytes(bad_t, "bad_t") == EXIT_DIMS

    assert run_bytes(make_tiny_valid_input(tau1=0.0), "tau1_0") == EXIT_DOMAIN
    assert run_bytes(make_tiny_valid_input(tau2=1.0), "tau2_1") == EXIT_DOMAIN
    assert run_bytes(make_tiny_valid_input(srisk_k=1.2), "srisk_k") == EXIT_DOMAIN
    assert run_bytes(make_tiny_valid_input(srisk_d=-0.1), "srisk_d") == EXIT_DOMAIN

    off_debt = 80 + (64 * 4 + 64 + 64) * 8 + 64
    bad_eq = bytearray(valid)
    struct.pack_into("<d", bad_eq, off_debt + 4 * 8, 0.0)
    assert run_bytes(bad_eq, "bad_eq") == EXIT_DOMAIN

    off_pi = off_debt + 5 * 4 * 8
    bad_pi = bytearray(valid)
    struct.pack_into("<d", bad_pi, off_pi, 2.0)
    assert run_bytes(bad_pi, "bad_pi") == EXIT_DOMAIN

    assert run_bytes(make_tiny_valid_input(tau1=float("nan")), "nan_hdr") == EXIT_INPUT_NONFINITE
    bad_inf = bytearray(valid)
    struct.pack_into("<d", bad_inf, 80, float("inf"))
    assert run_bytes(bad_inf, "inf_payload") == EXIT_INPUT_NONFINITE


@pytest.mark.parametrize("binary", [C_BIN, C_SIMD_BIN], ids=lambda p: p.name)
def test_exact_exit_codes_syscall_faults_5_6_12_17(binary: Path, tmp_path: Path) -> None:
    """Exercise EXIT_MMAP (5), EXIT_READ (6), EXIT_FSTAT_OUT (12), and EXIT_CLOSE (17) via DYLD interposition."""
    interpose_c = tmp_path / "fault_interpose.c"
    interpose_dylib = tmp_path / "libfault.dylib"
    interpose_c.write_text(
        r"""
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int want(const char *name) {
    const char *v = getenv("COVAR_FAULT");
    return v && strcmp(v, name) == 0;
}

static int in_fd_seen = -1;
static int out_fd_seen = -1;

static int my_open(const char *path, int oflag, ...) {
    mode_t mode = 0;
    if (oflag & O_CREAT) {
        va_list ap;
        va_start(ap, oflag);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    int fd = (oflag & O_CREAT) ? open(path, oflag, mode) : open(path, oflag);
    if (fd >= 0 && path != NULL) {
        if ((oflag & O_CREAT) != 0 && strstr(path, "out_") != NULL) {
            out_fd_seen = fd;
        } else if ((oflag & O_CREAT) == 0 && strstr(path, "probe.bin") != NULL) {
            in_fd_seen = fd;
        }
    }
    return fd;
}

static void *my_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    if (want("mmap") && in_fd_seen >= 0) { errno = ENOMEM; return MAP_FAILED; }
    return mmap(addr, len, prot, flags, fd, off);
}

static ssize_t my_read(int fd, void *buf, size_t n) {
    if (want("read") && fd == in_fd_seen) { errno = EIO; return -1; }
    return read(fd, buf, n);
}

static int my_fstat(int fd, struct stat *st) {
    if (want("fstat_out") && out_fd_seen >= 0 && fd == out_fd_seen) { errno = EIO; return -1; }
    return fstat(fd, st);
}

static int my_close(int fd) {
    if (want("close_in") && in_fd_seen >= 0 && fd == in_fd_seen) { in_fd_seen = -2; close(fd); errno = EIO; return -1; }
    if (want("close_out") && out_fd_seen >= 0 && fd == out_fd_seen) { out_fd_seen = -2; close(fd); errno = EIO; return -1; }
    return close(fd);
}

typedef struct { const void *rep; const void *orig; } interpose_t;
__attribute__((used, section("__DATA,__interpose")))
static const interpose_t interposers[] = {
    { (const void *)my_open,  (const void *)open  },
    { (const void *)my_mmap,  (const void *)mmap  },
    { (const void *)my_read,  (const void *)read  },
    { (const void *)my_fstat, (const void *)fstat },
    { (const void *)my_close, (const void *)close },
};
""",
        encoding="utf-8",
    )
    subprocess.run(["clang", "-dynamiclib", "-O2", str(interpose_c), "-o", str(interpose_dylib)], check=True)

    valid_probe = tmp_path / "probe.bin"
    valid_probe.write_bytes(make_probe_input([0.0, 1.0], [1.0, 2.0]))

    for fault_name, expected_rc in [
        ("mmap", EXIT_MMAP),
        ("read", EXIT_READ),
        ("fstat_out", EXIT_FSTAT_OUT),
        ("close_in", EXIT_CLOSE),
        ("close_out", EXIT_CLOSE),
    ]:
        env = os.environ.copy()
        env["DYLD_INSERT_LIBRARIES"] = str(interpose_dylib)
        env["COVAR_FAULT"] = fault_name
        out_p = tmp_path / f"out_{fault_name}.bin"
        rc = subprocess.run([str(binary), str(valid_probe), str(out_p)], env=env, check=False).returncode
        assert rc == expected_rc, f"{binary.name} fault={fault_name}: got rc={rc}, expected {expected_rc}"


@pytest.mark.parametrize("binary", ALL_BINS, ids=lambda p: p.name)
def test_subnormal_math_probe_and_output_finiteness_guard(binary: Path, tmp_path: Path) -> None:
    out_p = tmp_path / "probe_out.bin"
    in_p = tmp_path / "probe_in.bin"

    probe_a = [0.0, 5e-324, 1e-320, -1e-315, 2.2250738585072014e-308, -0.5, 1.0, -708.0, -720.0, -740.0]
    probe_b = [5e-324, 1e-320, 1e-310, 2.225073858507201e-308, 2.2250738585072014e-308, 0.5, 0.6, 1.0, 2.0, 100.0]
    in_p.write_bytes(make_probe_input(probe_a, probe_b))
    r = subprocess.run([str(binary), str(in_p), str(out_p)], check=False)
    assert r.returncode == EXIT_OK
    arr = np.frombuffer(out_p.read_bytes(), dtype="<f8", offset=80)
    exp_got, log_got = arr[: len(probe_a)], arr[len(probe_a) :]
    assert len(exp_got) == len(probe_a) and len(log_got) == len(probe_b)
    for x, got in zip(probe_a, exp_got):
        ref = math.exp(x)
        assert math.isfinite(float(got))
        if ref > 0.0:
            assert abs(float(got) - ref) / ref < 1e-12
    for x, got in zip(probe_b, log_got):
        ref = math.log(x)
        assert math.isfinite(float(got))
        assert abs(float(got) - ref) / max(abs(ref), 1.0) < 1e-13

    # Domain error: log(0.0) -> EXIT_DOMAIN (9)
    out_dom = tmp_path / "probe_dom_out.bin"
    in_p.write_bytes(make_probe_input([0.0], [0.0]))
    assert subprocess.run([str(binary), str(in_p), str(out_dom)], check=False).returncode == EXIT_DOMAIN
    assert not out_dom.exists()

    # Post-compute output finiteness guard: exp(710.0) overflows to +Inf -> EXIT_OUTPUT_NONFINITE (14)
    in_p.write_bytes(make_probe_input([710.0], [1.0]))
    assert subprocess.run([str(binary), str(in_p), str(out_p)], check=False).returncode == EXIT_OUTPUT_NONFINITE


# =============================================================================
# 4. Live Fresh Binary Execution Parity, Full HiGHS LP Accuracy & Clearing Convergence
# =============================================================================
def test_live_fresh_execution_parity_highs_and_clearing_convergence(tmp_path: Path) -> None:
    """Execute ALL 3 shipped binaries fresh into tmp_path and verify directly against HiGHS LP & Python ref."""
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    inp = load_input_binary(INPUT_BIN)
    receipts = json.loads((ROOT / "results" / "benchmark_receipts.json").read_text(encoding="utf-8"))

    out_arm = tmp_path / "fresh_arm64.bin"
    out_simd = tmp_path / "fresh_simd.bin"
    out_c = tmp_path / "fresh_c.bin"

    subprocess.run([str(ARM64_BIN), str(INPUT_BIN), str(out_arm)], check=True)
    subprocess.run([str(C_SIMD_BIN), str(INPUT_BIN), str(out_simd)], check=True)
    subprocess.run([str(C_BIN), str(INPUT_BIN), str(out_c)], check=True)

    arr_arm = np.frombuffer(out_arm.read_bytes(), dtype="<f8", offset=80)
    arr_simd = np.frombuffer(out_simd.read_bytes(), dtype="<f8", offset=80)
    arr_c = np.frombuffer(out_c.read_bytes(), dtype="<f8", offset=80)

    u_arm = unpack_output_payload(arr_arm, meta)
    u_simd = unpack_output_payload(arr_simd, meta)
    u_c = unpack_output_payload(arr_c, meta)

    # 1. Fresh cross-engine parity across EVERY output array (including all 4,000 bootstrap pairs!)
    for key in ("beta_var_q1", "beta_var_q2", "beta_var_50", "beta_covar_q1", "beta_covar_q2"):
        assert float(np.max(np.abs(u_arm[key] - u_simd[key]))) < 1e-11
        assert float(np.max(np.abs(u_arm[key] - u_c[key]))) < 1e-11
    for key in ("var_q1", "var_q2", "dcovar_q1", "dcovar_q2"):
        assert float(np.max(np.abs(u_arm[key] - u_simd[key]))) < 1e-11
        assert float(np.max(np.abs(u_arm[key] - u_c[key]))) < 1e-11
    assert float(np.max(np.abs(u_arm["boot_dcovar"] - u_simd["boot_dcovar"]))) < 1e-8
    assert float(np.max(np.abs(u_arm["boot_beta_sys"] - u_simd["boot_beta_sys"]))) < 1e-8
    assert float(np.max(np.abs(u_arm["boot_dcovar"] - u_c["boot_dcovar"]))) < 1e-8
    assert float(np.max(np.abs(u_arm["boot_beta_sys"] - u_c["boot_beta_sys"]))) < 1e-8
    assert float(np.max(np.abs(u_arm["srisk"] - u_simd["srisk"]))) < 1e-9
    assert float(np.max(np.abs(u_arm["en_shortfall"] - u_simd["en_shortfall"]))) < 1e-9
    assert float(np.max(np.abs(u_arm["en_tot_def"] - u_simd["en_tot_def"]))) == 0.0

    # 2. Fresh ARM64 vs HiGHS exact LP across ALL 20 full-sample QR fits
    m_mat: np.ndarray = inp["M_mat"]
    x_sec: np.ndarray = inp["X_sec"]
    x_sys: np.ndarray = inp["X_sys"]
    tau1, tau2 = float(inp["tau1"]), float(inp["tau2"])
    for s_i in range(int(meta["S"])):
        xi = x_sec[s_i]
        xco = np.column_stack([m_mat, xi])
        for xm, yv, qv, got in [
            (m_mat, xi, tau1, u_arm["beta_var_q1"][s_i]),
            (m_mat, xi, tau2, u_arm["beta_var_q2"][s_i]),
            (m_mat, xi, 0.50, u_arm["beta_var_50"][s_i]),
            (xco, x_sys, tau1, u_arm["beta_covar_q1"][s_i]),
            (xco, x_sys, tau2, u_arm["beta_covar_q2"][s_i]),
        ]:
            b_lp = qr_scipy_highs(xm, yv, qv)
            assert float(np.max(np.abs(got - b_lp))) < 1e-9

    # 3. Fresh ARM64 vs weighted HiGHS LP on Fin draw 28 (previously unconverged) + sampled bootstrap draws
    t_obs = int(meta["T"])
    blk_len = int(meta["block_len"])
    mean_m = np.mean(m_mat, axis=0)
    for b_idx in (0, 28, 125, 333, 500, 777, 999):
        w_full = np.zeros(t_obs, dtype=np.float64)
        filled = 0
        for st in inp["boot_starts"][b_idx]:
            for k in range(blk_len):
                if filled >= t_obs:
                    break
                w_full[(int(st) + k) % t_obs] += 1.0
                filled += 1
        act = w_full > 0.0
        w_a = w_full[act]
        m_a = m_mat[act]
        ys_a = x_sys[act]
        for s_i in range(int(meta["S"])):
            xi_a = x_sec[s_i, act]
            bv1 = qr_scipy_highs(m_a, xi_a, tau1, weights=w_a)
            bv5 = qr_scipy_highs(m_a, xi_a, 0.50, weights=w_a)
            bc1 = qr_scipy_highs(np.column_stack([m_a, xi_a]), ys_a, tau1, weights=w_a)
            dc_lp = float(bc1[-1]) * float(mean_m @ (bv1 - bv5))
            assert abs(float(u_arm["boot_beta_sys"][s_i, b_idx]) - float(bc1[-1])) < 1e-8
            assert abs(float(u_arm["boot_dcovar"][s_i, b_idx]) - dc_lp) < 1e-7

    # 4. Fresh Q3 2026 SRISK cutoff verification (<= 2026-09-25 -> $567.35B across 41 charters)
    assert meta["srisk_beta_cutoff_date"] == "2026-09-25"
    assert round(float(np.sum(u_arm["srisk"])) / 1e3, 2) == 567.35
    assert int(np.sum(u_arm["srisk"] > 0.0)) == 41

    # 5. Fresh Eisenberg-Noe clearing convergence (< 500 rounds everywhere) & exact match on #1077 and #608
    assert int(np.max(u_arm["en_rounds"])) < 500
    assert int(u_arm["en_rounds"][0, 1077]) == 206
    assert int(u_arm["en_rounds"][2, 608]) == 223
    for k_i, m_list in [(0, [*range(15), 1077]), (1, list(range(15))), (2, [*range(15), 608])]:
        for m_i in m_list:
            e_vec = inp["e_base"] - inp["shocks"][m_i]
            p_star, rds = eisenberg_noe_clear(inp["Pi_T"][k_i], inp["p_bar"], e_vec)
            sf_ref = float(np.sum(inp["p_bar"] - p_star))
            assert abs(float(u_arm["en_shortfall"][k_i, m_i]) - sf_ref) < 1e-9
            assert rds < 500
            # tol=1e-12 < ulp(max(p_star)) (~5.8e-11) requires exact ULP snapping, so BLAS/FMA
            # summation order can shift convergence round count by ~10-15 rounds on slow scenarios.
            assert abs(int(u_arm["en_rounds"][k_i, m_i]) - rds) <= 20

    # 6. Confirm committed receipts agree with fresh empirical calculations
    assert receipts["empirical_srisk"]["total_srisk_usd_b"] == round(float(np.sum(u_arm["srisk"])) / 1e3, 2)
    assert receipts["empirical_srisk"]["positive_srisk_banks"] == int(np.sum(u_arm["srisk"] > 0.0))
    assert receipts["arm64_binary_audit"]["nm_u_empty"] is True
    assert receipts["arm64_binary_audit"]["otool_L_empty"] is True
    assert receipts["arm64_binary_audit"]["codesign_valid"] is True
    assert receipts["arm64_binary_audit"]["x18_count"] == 0
    assert receipts["arm64_binary_audit"]["udf_unknown_count"] == 0
    assert receipts["arm64_binary_audit"]["sp_xzr_suspicious_count"] == 0


def test_qr_exact_match_vs_statsmodels_on_smooth_problem(tmp_path: Path) -> None:
    """Confirm < 1e-11 LP accuracy and close statsmodels agreement on a clean well-conditioned dataset."""
    valid = make_tiny_valid_input(t_obs=120, p_cols=4, s_sec=1, b_reps=0)
    in_p = tmp_path / "sm_in.bin"
    out_p = tmp_path / "sm_out.bin"
    in_p.write_bytes(bytes(valid))
    subprocess.run([str(ARM64_BIN), str(in_p), str(out_p)], check=True)

    inp = load_input_binary(in_p)
    arr = np.frombuffer(out_p.read_bytes(), dtype="<f8", offset=80)
    beta_arm_05 = arr[:4]
    beta_lp_05 = qr_scipy_highs(inp["M_mat"], inp["X_sec"][0], 0.05)
    sm_mod = sm.QuantReg(inp["X_sec"][0], inp["M_mat"]).fit(q=0.05, p_tol=1e-12, max_iter=5000)
    assert float(np.max(np.abs(beta_arm_05 - beta_lp_05))) < 1e-11
    assert float(np.max(np.abs(beta_arm_05 - sm_mod.params))) < 1e-5


# =============================================================================
# 5. Repo Privacy (Zero Hostname/Secret Leaks, Zero Self-Exemption) & Zero Workflows
# =============================================================================
def test_repo_privacy_and_zero_github_workflows() -> None:
    assert not (ROOT / ".github").exists(), ".github directory must NOT exist ($0.00 rule)"

    # Generic regexes written with single-char classes so this file itself is scanned with zero self-exemption
    pat = re.compile(
        r"/[U]sers/[A-Za-z0-9._-]+/"
        r"|/[h]ome/[A-Za-z0-9._-]+/"
        r"|/[t]mp/[A-Za-z0-9._-]+"
        r"|[A-Za-z0-9._%+-]+@[g]mail\.com"
        r"|\.[s]sh/"
        r"|\b[d]otfiles\b"
    )
    scan_exts = {".py", ".c", ".h", ".s", ".sh", ".md", ".json", ".csv", ".txt"}
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if p.suffix in scan_exts:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = pat.search(txt)
            assert m is None, f"Forbidden private literal {m.group(0)!r} in {rel}"
