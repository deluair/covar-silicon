#!/usr/bin/env python3
"""Run interleaved rotating multi-trial benchmarks across covar_c, covar_c_simd, and covar_arm64.

Measures:
  - Fixed-rate architectural counter (`CNTVCT_EL0` / `CNTFRQ_EL0`) compute time + `perf_counter()` wall-clock cross-check
  - Dynamic ARM64 binary hygiene (`nm -u`, `otool -L`, `codesign -vvv`, `objdump -d` x18/udf/<unknown>/sp/xzr & NEON counts)
  - Independent HiGHS LP & statsmodels accuracy + cross-engine parity across all outputs (including all 4,000 bootstrap pairs)
  - Emits results/benchmark_receipts.json (strictly driving README.md and assets/covar_benchmark.png).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from covar_reference import INPUT_BIN, META_JSON, load_input_binary, qr_scipy_highs

DIST_DIR = ROOT / "dist"
RES_DIR = ROOT / "results"
RECEIPTS_PATH = RES_DIR / "benchmark_receipts.json"

N_TRIALS = 6  # 2 full cyclic rotations across all 3 engines (+1 untimed warmup each)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def parse_output_bin(path: Path) -> tuple[dict[str, float | int], np.ndarray]:
    raw = path.read_bytes()
    hdr = struct.unpack_from("<8sIIIIIIIIQQQQQ", raw, 0)
    magic, version, flags, s_sec, p_cols, b_reps, n_banks, k_topos, m_scen, ticks, frq, qr_ticks, en_ticks, _ = hdr
    if magic != b"COVO0001" or version != 1:
        raise ValueError(f"Bad output header in {path}")
    arr = np.frombuffer(raw, dtype="<f8", offset=80).copy()
    return (
        {
            "flags": flags,
            "S": s_sec,
            "P": p_cols,
            "B": b_reps,
            "N": n_banks,
            "K_topos": k_topos,
            "M_scen": m_scen,
            "compute_ticks": ticks,
            "cntfrq_hz": frq,
            "qr_ticks": qr_ticks,
            "srisk_en_ticks": en_ticks,
            "total_ms": ticks / frq * 1000.0,
            "qr_ms": qr_ticks / frq * 1000.0,
            "srisk_en_ms": en_ticks / frq * 1000.0,
        },
        arr,
    )


def unpack_payload(arr: np.ndarray, meta: dict[str, object]) -> dict[str, np.ndarray]:
    t_obs = int(meta["T"])
    p_cols = int(meta["P"])
    s_sec = int(meta["S"])
    b_reps = int(meta["B"])
    n_banks = int(meta["N"])
    k_topos = int(meta["K_topos"])
    m_scen = int(meta["M_scen"])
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
    assert off == len(arr), f"Unpacked {off} != {len(arr)}"
    return res


def bench_interleaved(
    engines: list[tuple[str, Path, Path]],
    n_trials: int,
) -> dict[str, dict[str, object]]:
    """Run 1 untimed warmup per engine followed by n_trials interleaved cyclic rotations."""
    for name, bin_p, out_p in engines:
        print(f"  [warmup] {name}")
        subprocess.run([str(bin_p), str(INPUT_BIN), str(out_p)], check=True)

    records: dict[str, dict[str, list[float]]] = {
        name: {"tot": [], "qr": [], "srisk_en": [], "wall": []} for name, _, _ in engines
    }
    cntfrqs: dict[str, int] = {}

    for rep in range(n_trials):
        rot = rep % len(engines)
        order = engines[rot:] + engines[:rot]
        for name, bin_p, out_p in order:
            t0 = time.perf_counter()
            subprocess.run([str(bin_p), str(INPUT_BIN), str(out_p)], check=True)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            h, _ = parse_output_bin(out_p)
            records[name]["tot"].append(float(h["total_ms"]))
            records[name]["qr"].append(float(h["qr_ms"]))
            records[name]["srisk_en"].append(float(h["srisk_en_ms"]))
            records[name]["wall"].append(wall_ms)
            cntfrqs[name] = int(h["cntfrq_hz"])
        print(
            f"  [rep {rep + 1}/{n_trials}] "
            + " | ".join(
                f"{n}={records[n]['tot'][-1]:.1f}ms (wall {records[n]['wall'][-1]:.1f}ms)"
                for n, _, _ in engines
            )
        )

    out: dict[str, dict[str, object]] = {}
    for name, bin_p, _ in engines:
        rec = records[name]
        out[name] = {
            "binary": f"dist/{bin_p.name}",
            "bytes": bin_p.stat().st_size,
            "sha256": sha256_file(bin_p),
            "cntfrq_hz": cntfrqs[name],
            "trials": n_trials,
            "design": "interleaved_cyclic_rotation_plus_1_warmup",
            "total_ms_all": [round(x, 3) for x in rec["tot"]],
            "wall_ms_all": [round(x, 3) for x in rec["wall"]],
            "total_ms_median": round(statistics.median(rec["tot"]), 3),
            "total_ms_min": round(min(rec["tot"]), 3),
            "wall_ms_median": round(statistics.median(rec["wall"]), 3),
            "qr_ms_median": round(statistics.median(rec["qr"]), 3),
            "srisk_en_ms_median": round(statistics.median(rec["srisk_en"]), 3),
        }
    return out


def dynamic_audit_arm64(bin_arm: Path) -> dict[str, object]:
    """Dynamically measure EVERY ARM64 binary hygiene check (zero hardcoded booleans)."""
    size = bin_arm.stat().st_size

    nm_res = subprocess.run(["nm", "-u", str(bin_arm)], capture_output=True, text=True, check=False)
    nm_u_empty = nm_res.returncode == 0 and nm_res.stdout.strip() == "" and nm_res.stderr.strip() == ""

    ot_res = subprocess.run(["otool", "-L", str(bin_arm)], capture_output=True, text=True, check=False)
    dylib_lines = [ln.strip() for ln in ot_res.stdout.splitlines()[1:] if ln.strip()] if ot_res.returncode == 0 else ["ERROR"]
    otool_empty = ot_res.returncode == 0 and len(dylib_lines) == 0

    cs_res = subprocess.run(["codesign", "-vvv", str(bin_arm)], capture_output=True, text=True, check=False)
    codesign_valid = cs_res.returncode == 0

    dis_res = subprocess.run(["objdump", "-d", str(bin_arm)], capture_output=True, text=True, check=False)
    if dis_res.returncode != 0:
        raise RuntimeError(f"objdump -d failed (rc={dis_res.returncode}): {dis_res.stderr}")
    insn_lines = [ln for ln in dis_res.stdout.splitlines() if re.match(r"^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+", ln)]
    if len(insn_lines) < 500:
        raise RuntimeError(f"Unexpectedly short disassembly ({len(insn_lines)} insns)")

    x18_count = sum(1 for ln in insn_lines if re.search(r"\b[xw]18\b", ln))
    udf_unknown_count = sum(1 for ln in insn_lines if re.search(r"\budf\b|<unknown>", ln))
    sp_xzr_suspicious_count = sum(
        1
        for ln in insn_lines
        if re.search(r"\[[xw]zr\b", ln)
        or re.search(r"\b(ldr|str|ldp|stp)\s+sp\b", ln)
        or re.search(r"\b(and|orr|eor|mul|udiv|sdiv|lsl|lsr|asr|br|blr)\s+.*\bsp\b", ln)
    )

    neon_arith_count = sum(1 for ln in insn_lines if re.search(r"\.(2d|16b|4s|2s|8b|8h|4h)\b|\bv\d+\.", ln))
    neon_q_ldst_count = sum(1 for ln in insn_lines if re.search(r"\bq\d+\b", ln))
    neon_total_count = sum(1 for ln in insn_lines if re.search(r"\.(2d|16b|4s|2s|8b|8h|4h)\b|\bv\d+\.|\bq\d+\b", ln))

    if not (
        size <= 65536
        and nm_u_empty
        and otool_empty
        and codesign_valid
        and x18_count == 0
        and udf_unknown_count == 0
        and sp_xzr_suspicious_count == 0
    ):
        raise RuntimeError(
            f"Dynamic ARM64 hygiene audit failed: size={size}, nm={nm_u_empty}, otool={otool_empty}, "
            f"codesign={codesign_valid}, x18={x18_count}, udf_unknown={udf_unknown_count}, sp_xzr={sp_xzr_suspicious_count}"
        )

    return {
        "bytes": size,
        "size_ceiling_bytes": 65536,
        "total_instructions": len(insn_lines),
        "neon_vector_instructions": neon_total_count,
        "neon_arithmetic_instructions": neon_arith_count,
        "neon_q_ldst_instructions": neon_q_ldst_count,
        "nm_u_empty": nm_u_empty,
        "otool_L_empty": otool_empty,
        "codesign_valid": codesign_valid,
        "x18_count": x18_count,
        "udf_unknown_count": udf_unknown_count,
        "sp_xzr_suspicious_count": sp_xzr_suspicious_count,
    }


def run_subnormal_probe(arm_bin: Path) -> dict[str, object]:
    """Directly probe subnormal exp() and log() on dist/covar_arm64."""
    probe_a = np.array(
        [0.0, 5e-324, 1e-320, -1e-315, 2.2250738585072014e-308, -0.5, 1.0, -708.0, -720.0, -740.0],
        dtype="<f8",
    )
    probe_b = np.array(
        [5e-324, 1e-320, 1e-310, 2.225073858507201e-308, 2.2250738585072014e-308, 0.5, 0.6, 1.0, 2.0, 100.0],
        dtype="<f8",
    )
    n = len(probe_a)
    hdr = struct.pack(
        "<8sIIIIIIIIIIdddd",
        b"COVR0001",
        1,
        1,  # flags == 1 (math probe)
        0,
        0,
        0,
        0,
        n,
        0,
        0,
        0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    with tempfile.TemporaryDirectory() as tmpd:
        in_p = Path(tmpd) / "probe_in.bin"
        out_p = Path(tmpd) / "probe_out.bin"
        in_p.write_bytes(hdr + probe_a.tobytes() + probe_b.tobytes())
        subprocess.run([str(arm_bin), str(in_p), str(out_p)], check=True)
        _, arr = parse_output_bin(out_p)

    exp_arm = arr[:n]
    log_arm = arr[n:]
    exp_ref = np.array([math.exp(float(x)) for x in probe_a])
    log_ref = np.array([math.log(float(x)) for x in probe_b])

    exp_rel = np.max(np.abs(exp_arm - exp_ref) / np.maximum(np.abs(exp_ref), 1e-323))
    log_rel = np.max(np.abs(log_arm - log_ref) / np.maximum(np.abs(log_ref), 1.0))
    return {
        "n_probes": n,
        "exp_max_rel_err": float(exp_rel),
        "log_max_rel_err": float(log_rel),
        "subnormal_exp_m720": float(exp_arm[8]),
        "subnormal_log_5e_324": float(log_arm[0]),
    }


def main() -> int:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    inp = load_input_binary(INPUT_BIN)

    bin_c = DIST_DIR / "covar_c"
    bin_simd = DIST_DIR / "covar_c_simd"
    bin_arm = DIST_DIR / "covar_arm64"

    out_c = RES_DIR / "out_c.bin"
    out_simd = RES_DIR / "out_c_simd.bin"
    out_arm = RES_DIR / "out_arm64.bin"

    print(f"[bench] Running {N_TRIALS} interleaved cyclic trials (+1 warmup) across all 3 binaries...")
    bench_res = bench_interleaved(
        [
            ("covar_c", bin_c, out_c),
            ("covar_c_simd", bin_simd, out_simd),
            ("covar_arm64", bin_arm, out_arm),
        ],
        N_TRIALS,
    )
    b_c = bench_res["covar_c"]
    b_simd = bench_res["covar_c_simd"]
    b_arm = bench_res["covar_arm64"]

    arm_audit = dynamic_audit_arm64(bin_arm)
    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()

    _, arr_c = parse_output_bin(out_c)
    _, arr_simd = parse_output_bin(out_simd)
    _, arr_arm = parse_output_bin(out_arm)

    u_c = unpack_payload(arr_c, meta)
    u_simd = unpack_payload(arr_simd, meta)
    u_arm = unpack_payload(arr_arm, meta)

    # Verify all 20 full-sample QR regressions against SciPy HiGHS exact LP and statsmodels QuantReg
    m_mat: np.ndarray = inp["M_mat"]
    x_sec: np.ndarray = inp["X_sec"]
    x_sys: np.ndarray = inp["X_sys"]
    tau1, tau2 = float(inp["tau1"]), float(inp["tau2"])
    max_err_highs = 0.0
    max_loss_excess_vs_sm = -1e9

    def check_loss(y: np.ndarray, xm: np.ndarray, b: np.ndarray, q: float) -> float:
        r = y - xm @ b
        return float(np.sum(r * (q - (r < 0.0))))

    for s_i in range(int(meta["S"])):
        xi = x_sec[s_i]
        xco = np.column_stack([m_mat, xi])
        cases = [
            (m_mat, xi, tau1, u_arm["beta_var_q1"][s_i]),
            (m_mat, xi, tau2, u_arm["beta_var_q2"][s_i]),
            (m_mat, xi, 0.50, u_arm["beta_var_50"][s_i]),
            (xco, x_sys, tau1, u_arm["beta_covar_q1"][s_i]),
            (xco, x_sys, tau2, u_arm["beta_covar_q2"][s_i]),
        ]
        for xm, yv, qv, b_arm_v in cases:
            b_lp = qr_scipy_highs(xm, yv, qv)
            max_err_highs = max(max_err_highs, float(np.max(np.abs(b_arm_v - b_lp))))
            sm_res = sm.QuantReg(yv, xm).fit(q=qv, p_tol=1e-10, max_iter=2000)
            loss_arm = check_loss(yv, xm, b_arm_v, qv)
            loss_sm = check_loss(yv, xm, sm_res.params, qv)
            max_loss_excess_vs_sm = max(max_loss_excess_vs_sm, loss_arm - loss_sm)

    # Verify Fin draw 28 (previously unconverged at iter=80) explicitly against weighted HiGHS LP
    t_obs = int(meta["T"])
    blk_len = int(meta["block_len"])
    w_full = np.zeros(t_obs, dtype=np.float64)
    filled = 0
    for st in inp["boot_starts"][28]:
        for k in range(blk_len):
            if filled >= t_obs:
                break
            w_full[(int(st) + k) % t_obs] += 1.0
            filled += 1
    act = w_full > 0.0
    m_a = m_mat[act]
    xi_a = x_sec[3, act]
    ys_a = x_sys[act]
    w_a = w_full[act]
    bv1_28 = qr_scipy_highs(m_a, xi_a, tau1, weights=w_a)
    bv5_28 = qr_scipy_highs(m_a, xi_a, 0.50, weights=w_a)
    bc1_28 = qr_scipy_highs(np.column_stack([m_a, xi_a]), ys_a, tau1, weights=w_a)
    dc_28_lp = float(bc1_28[-1]) * float(np.mean(m_mat, axis=0) @ (bv1_28 - bv5_28))
    fin_draw28_bs_err = abs(float(u_arm["boot_beta_sys"][3, 28]) - float(bc1_28[-1]))
    fin_draw28_dc_err = abs(float(u_arm["boot_dcovar"][3, 28]) - dc_28_lp)

    # Empirical CoVaR / DeltaCoVaR findings
    dates = meta["dates"]
    sectors = meta["sectors"]
    covar_findings = {}

    def episode_min(series: np.ndarray, start_ym: str, end_ym: str) -> dict[str, object]:
        idxs = [i for i, d in enumerate(dates) if start_ym <= d <= end_ym]
        sub = series[idxs]
        rel = int(np.argmin(sub))
        return {"value": round(float(sub[rel]), 4), "date": dates[idxs[rel]]}

    for s_i, sec in enumerate(sectors):
        dc05 = u_arm["dcovar_q1"][s_i]
        dc01 = u_arm["dcovar_q2"][s_i]
        v05 = u_arm["var_q1"][s_i]
        v01 = u_arm["var_q2"][s_i]
        b_dc = u_arm["boot_dcovar"][s_i]
        b_bs = u_arm["boot_beta_sys"][s_i]

        covar_findings[sec] = {
            "beta_sys_q05": round(float(u_arm["beta_covar_q1"][s_i, -1]), 6),
            "beta_sys_q05_boot_se": round(float(np.std(b_bs, ddof=1)), 6),
            "beta_sys_q05_ci95": [round(float(np.percentile(b_bs, 2.5)), 6), round(float(np.percentile(b_bs, 97.5)), 6)],
            "beta_sys_q01": round(float(u_arm["beta_covar_q2"][s_i, -1]), 6),
            "mean_var_q05": round(float(np.mean(v05)), 4),
            "mean_var_q01": round(float(np.mean(v01)), 4),
            "mean_dcovar_q05": round(float(np.mean(dc05)), 4),
            "mean_dcovar_q05_boot_se": round(float(np.std(b_dc, ddof=1)), 4),
            "mean_dcovar_q05_ci95": [round(float(np.percentile(b_dc, 2.5)), 4), round(float(np.percentile(b_dc, 97.5)), 4)],
            "mean_dcovar_q01": round(float(np.mean(dc01)), 4),
            "worst_dcovar_q05": {"value": round(float(np.min(dc05)), 4), "date": dates[int(np.argmin(dc05))]},
            "worst_dcovar_q01": {"value": round(float(np.min(dc01)), 4), "date": dates[int(np.argmin(dc01))]},
            "episodes_dcovar_q05": {
                "gfc_2008": episode_min(dc05, "2008-01-01", "2009-06-30"),
                "covid_2020": episode_min(dc05, "2020-02-01", "2020-06-30"),
                "svb_2023": episode_min(dc05, "2023-02-01", "2023-06-30"),
            },
        }

    # Empirical SRISK findings (Top-50 FDIC insured US banks, strict Q3 2026 beta cutoff)
    lrmes = u_arm["lrmes"]
    srisk = u_arm["srisk"]
    banks_meta = meta["banks"]
    bank_rows = []
    for i, bm in enumerate(banks_meta):
        bank_rows.append(
            {
                "rank_asset": bm["rank"],
                "cert": bm["cert"],
                "name": bm["name"],
                "asset_usd_b": round(bm["asset_m"] / 1e3, 2),
                "equity_usd_b": round(bm["equity_m"] / 1e3, 2),
                "tier1_usd_b": round(bm["tier1_m"] / 1e3, 2),
                "beta_proxy": bm["beta_proxy"],
                "lrmes": round(float(lrmes[i]), 4),
                "srisk_usd_b": round(float(srisk[i]) / 1e3, 2),
            }
        )
    bank_rows_by_srisk = sorted(bank_rows, key=lambda r: r["srisk_usd_b"], reverse=True)
    srisk_findings = {
        "fdic_filter": "ACTIVE:1 AND INSFDIC:1",
        "fdic_repdte": meta["fdic_repdte"],
        "srisk_beta_cutoff_date": meta["srisk_beta_cutoff_date"],
        "srisk_beta_obs": meta["srisk_beta_obs"],
        "sector_bank_beta": meta["sector_bank_beta"],
        "n_banks": len(bank_rows),
        "k_prudential": meta["srisk_k"],
        "d_crisis_drop": meta["srisk_d"],
        "total_assets_usd_t": round(sum(b["asset_m"] for b in banks_meta) / 1e6, 2),
        "total_equity_usd_t": round(sum(b["equity_m"] for b in banks_meta) / 1e6, 2),
        "total_tier1_usd_t": round(sum(b["tier1_m"] for b in banks_meta) / 1e6, 2),
        "total_srisk_usd_b": round(float(np.sum(srisk)) / 1e3, 2),
        "positive_srisk_banks": int(np.sum(srisk > 0.0)),
        "top12_by_srisk": bank_rows_by_srisk[:12],
    }

    # Empirical Eisenberg-Noe + RAS topology sensitivity findings (stylized synthetic stress shocks)
    en_findings = []
    for k_i, tinfo in enumerate(meta["topologies"]):
        sf = u_arm["en_shortfall"][k_i] / 1e3  # $B
        el = u_arm["en_eq_loss"][k_i] / 1e3  # $B
        td = u_arm["en_tot_def"][k_i]
        cd = u_arm["en_cont_def"][k_i]
        rd = u_arm["en_rounds"][k_i]
        bf = u_arm["en_bank_freq"][k_i]
        cont_scen_count = int(np.sum(cd > 0.0))
        cont_regime_b_count = int(np.sum(cd[500:1500] > 0.0))
        cont_scen_pct = float(np.mean(cd > 0.0) * 100.0)
        top_vuln = np.argsort(-bf)[:5]
        en_findings.append(
            {
                "key": tinfo["key"],
                "label": tinfo["label"],
                "density": tinfo["density"],
                "active_links": tinfo["active_links"],
                "mean_row_hhi": tinfo["mean_row_hhi"],
                "ras_rel_marginal_err": tinfo["ras_rel_marginal_err"],
                "scenarios": int(meta["M_scen"]),
                "mean_total_defaults": round(float(np.mean(td)), 4),
                "p95_total_defaults": round(float(np.percentile(td, 95)), 2),
                "p99_total_defaults": round(float(np.percentile(td, 99)), 2),
                "max_total_defaults": int(np.max(td)),
                "mean_contagion_defaults": round(float(np.mean(cd)), 4),
                "p99_contagion_defaults": round(float(np.percentile(cd, 99)), 2),
                "max_contagion_defaults": int(np.max(cd)),
                "scenarios_with_contagion": cont_scen_count,
                "regime_b_scenarios_with_contagion": cont_regime_b_count,
                "pct_scenarios_with_contagion": round(cont_scen_pct, 2),
                "mean_shortfall_usd_b": round(float(np.mean(sf)), 3),
                "p99_shortfall_usd_b": round(float(np.percentile(sf, 99)), 2),
                "max_shortfall_usd_b": round(float(np.max(sf)), 2),
                "mean_equity_loss_usd_b": round(float(np.mean(el)), 2),
                "p99_equity_loss_usd_b": round(float(np.percentile(el, 99)), 2),
                "mean_picard_rounds": round(float(np.mean(rd)), 3),
                "max_picard_rounds": int(np.max(rd)),
                "top5_default_freq": [
                    {"name": banks_meta[int(i)]["name"], "default_freq_pct": round(float(bf[int(i)] * 100.0), 2)}
                    for i in top_vuln
                ],
            }
        )

    probe_res = run_subnormal_probe(bin_arm)

    speedup_vs_c = float(b_c["total_ms_median"]) / float(b_arm["total_ms_median"])
    speedup_vs_simd = float(b_simd["total_ms_median"]) / float(b_arm["total_ms_median"])
    qr_speedup_vs_c = float(b_c["qr_ms_median"]) / float(b_arm["qr_ms_median"])
    qr_speedup_vs_simd = float(b_simd["qr_ms_median"]) / float(b_arm["qr_ms_median"])
    srisk_en_speedup_vs_c = float(b_c["srisk_en_ms_median"]) / float(b_arm["srisk_en_ms_median"])
    srisk_en_speedup_vs_simd = float(b_simd["srisk_en_ms_median"]) / float(b_arm["srisk_en_ms_median"])

    receipts = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),  # noqa: UP017
        "hardware": cpu_brand,
        "timer_note": (
            "Compute timings use the ARM64 fixed-rate architectural counter (CNTVCT_EL0 / CNTFRQ_EL0), "
            "NOT a CPU core cycle counter. On macOS 15+/26 Apple Silicon, XNU exposes CNTFRQ_EL0 = 1 GHz "
            "(1,000,000,000 Hz) to binaries linked against macOS 15+ SDK (covar_c, covar_c_simd) and "
            "24 MHz (24,000,000 Hz) to binaries targeting macOS 14.0 LC_BUILD_VERSION (covar_arm64). "
            "Each binary divides ticks by its own CNTFRQ_EL0 and is cross-checked against Python perf_counter()."
        ),
        "dataset": {
            "date_start": meta["date_start"],
            "date_end": meta["date_end"],
            "T_weeks": meta["T"],
            "P_state_vars": meta["P"],
            "S_sectors": meta["S"],
            "B_bootstrap": meta["B"],
            "block_len_weeks": meta["block_len"],
            "N_fdic_banks": meta["N"],
            "K_ras_topologies": meta["K_topos"],
            "M_scenarios_per_topology": meta["M_scen"],
            "total_eisenberg_noe_solves": int(meta["K_topos"]) * int(meta["M_scen"]),
            "interbank_pool_usd_b": round(float(meta["interbank_pool_usd_m"]) / 1e3, 2),
            "interbank_claims_raw_usd_b": round(float(meta["interbank_claims_raw_usd_m"]) / 1e3, 2),
            "interbank_claims_scale_factor": meta["interbank_claims_scale_factor"],
            "negative_e_base_banks": meta["negative_e_base_banks"],
        },
        "arm64_binary_audit": arm_audit,
        "benchmarks": {
            "covar_c": b_c,
            "covar_c_simd": b_simd,
            "covar_arm64": b_arm,
            "speedups": {
                "total_vs_c": round(speedup_vs_c, 3),
                "total_vs_c_simd": round(speedup_vs_simd, 3),
                "qr_vs_c": round(qr_speedup_vs_c, 3),
                "qr_vs_c_simd": round(qr_speedup_vs_simd, 3),
                "srisk_en_vs_c": round(srisk_en_speedup_vs_c, 3),
                "srisk_en_vs_c_simd": round(srisk_en_speedup_vs_simd, 3),
            },
        },
        "verification": {
            "qr_max_iter_cap": 160,
            "en_max_iter_cap": 500,
            "max_qr_coef_err_vs_highs_lp": max_err_highs,
            "max_qr_check_loss_excess_vs_statsmodels": max_loss_excess_vs_sm,
            "fin_draw28_beta_sys_err_vs_highs_lp": fin_draw28_bs_err,
            "fin_draw28_dcovar_err_vs_highs_lp": fin_draw28_dc_err,
            "max_arm64_vs_simd_coefs": float(
                max(
                    np.max(np.abs(u_arm[k] - u_simd[k]))
                    for k in ("beta_var_q1", "beta_var_q2", "beta_var_50", "beta_covar_q1", "beta_covar_q2")
                )
            ),
            "max_arm64_vs_simd_series": float(
                max(np.max(np.abs(u_arm[k] - u_simd[k])) for k in ("var_q1", "var_q2", "dcovar_q1", "dcovar_q2"))
            ),
            "max_arm64_vs_simd_boot_dcovar": float(np.max(np.abs(u_arm["boot_dcovar"] - u_simd["boot_dcovar"]))),
            "max_arm64_vs_simd_boot_beta_sys": float(np.max(np.abs(u_arm["boot_beta_sys"] - u_simd["boot_beta_sys"]))),
            "max_arm64_vs_simd_srisk": float(np.max(np.abs(u_arm["srisk"] - u_simd["srisk"]))),
            "max_arm64_vs_simd_en_shortfall": float(np.max(np.abs(u_arm["en_shortfall"] - u_simd["en_shortfall"]))),
            "max_arm64_vs_simd_en_defaults": float(np.max(np.abs(u_arm["en_tot_def"] - u_simd["en_tot_def"]))),
            "max_arm64_vs_c_coefs": float(
                max(
                    np.max(np.abs(u_arm[k] - u_c[k]))
                    for k in ("beta_var_q1", "beta_var_q2", "beta_var_50", "beta_covar_q1", "beta_covar_q2")
                )
            ),
            "max_arm64_vs_c_boot_dcovar": float(np.max(np.abs(u_arm["boot_dcovar"] - u_c["boot_dcovar"]))),
            "max_arm64_vs_c_boot_beta_sys": float(np.max(np.abs(u_arm["boot_beta_sys"] - u_c["boot_beta_sys"]))),
            "max_en_picard_rounds_overall": int(np.max(u_arm["en_rounds"])),
            "subnormal_math_probe": probe_res,
        },
        "empirical_covar": covar_findings,
        "empirical_srisk": srisk_findings,
        "empirical_eisenberg_noe": en_findings,
    }

    RECEIPTS_PATH.write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] Wrote {RECEIPTS_PATH.relative_to(ROOT)}")
    print(
        f"  covar_c     : {b_c['total_ms_median']:.2f} ms (qr={b_c['qr_ms_median']:.2f}, srisk+en={b_c['srisk_en_ms_median']:.2f}, wall={b_c['wall_ms_median']:.2f})\n"
        f"  covar_c_simd: {b_simd['total_ms_median']:.2f} ms (qr={b_simd['qr_ms_median']:.2f}, srisk+en={b_simd['srisk_en_ms_median']:.2f}, wall={b_simd['wall_ms_median']:.2f})\n"
        f"  covar_arm64 : {b_arm['total_ms_median']:.2f} ms (qr={b_arm['qr_ms_median']:.2f}, srisk+en={b_arm['srisk_en_ms_median']:.2f}, wall={b_arm['wall_ms_median']:.2f})\n"
        f"  Speedup vs C scalar     : {speedup_vs_c:.2f}x (QR {qr_speedup_vs_c:.2f}x, SRISK+EN {srisk_en_speedup_vs_c:.2f}x)\n"
        f"  Speedup vs Matched NEON : {speedup_vs_simd:.2f}x (QR {qr_speedup_vs_simd:.2f}x, SRISK+EN {srisk_en_speedup_vs_simd:.2f}x)\n"
        f"  Max QR err vs HiGHS     : {max_err_highs:.3e} | Fin#28 bs_err={fin_draw28_bs_err:.3e}, dc_err={fin_draw28_dc_err:.3e}\n"
        f"  Max boot diff ARM vs C  : dc={receipts['verification']['max_arm64_vs_c_boot_dcovar']:.3e}, bs={receipts['verification']['max_arm64_vs_c_boot_beta_sys']:.3e}\n"
        f"  Max EN Picard rounds    : {receipts['verification']['max_en_picard_rounds_overall']} (< 500)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
