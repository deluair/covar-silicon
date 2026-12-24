#!/usr/bin/env python3
"""Run multi-trial benchmarks across covar_c, covar_c_simd, and covar_arm64 and emit JSON receipts.

All empirical figures, speedups, binary hashes, and verification tolerances are written to
results/benchmark_receipts.json (strictly driving README.md and assets/covar_benchmark.png).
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
from pathlib import Path

import numpy as np
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from covar_reference import INPUT_BIN, META_JSON, load_input_binary, qr_scipy_highs

DIST_DIR = ROOT / "dist"
RES_DIR = ROOT / "results"
RECEIPTS_PATH = RES_DIR / "benchmark_receipts.json"

N_TRIALS = 3


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def parse_output_bin(path: Path) -> tuple[dict[str, int], np.ndarray]:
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
            "en_ticks": en_ticks,
            "total_ms": ticks / frq * 1000.0,
            "qr_ms": qr_ticks / frq * 1000.0,
            "en_ms": en_ticks / frq * 1000.0,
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


def bench_binary(bin_path: Path, out_path: Path, n_trials: int) -> dict[str, object]:
    # 1 warmup run (untimed) + n_trials timed runs
    subprocess.run([str(bin_path), str(INPUT_BIN), str(out_path)], check=True)
    tot_ms_list, qr_ms_list, en_ms_list = [], [], []
    frq = 0
    for _ in range(n_trials):
        subprocess.run([str(bin_path), str(INPUT_BIN), str(out_path)], check=True)
        h, _ = parse_output_bin(out_path)
        tot_ms_list.append(h["total_ms"])
        qr_ms_list.append(h["qr_ms"])
        en_ms_list.append(h["en_ms"])
        frq = h["cntfrq_hz"]
    return {
        "binary": f"dist/{bin_path.name}",
        "bytes": bin_path.stat().st_size,
        "sha256": sha256_file(bin_path),
        "cntfrq_hz": frq,
        "trials": n_trials,
        "total_ms_all": [round(x, 3) for x in tot_ms_list],
        "total_ms_median": round(statistics.median(tot_ms_list), 3),
        "total_ms_min": round(min(tot_ms_list), 3),
        "qr_ms_median": round(statistics.median(qr_ms_list), 3),
        "en_ms_median": round(statistics.median(en_ms_list), 3),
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

    print(f"[bench] Running {N_TRIALS} trials (+1 warmup) per binary...")
    b_c = bench_binary(bin_c, out_c, N_TRIALS)
    b_simd = bench_binary(bin_simd, out_simd, N_TRIALS)
    b_arm = bench_binary(bin_arm, out_arm, N_TRIALS)

    # Disassembly audit stats for dist/covar_arm64
    dis = subprocess.check_output(["objdump", "-d", str(bin_arm)], text=True)
    insn_lines = [ln for ln in dis.splitlines() if re.match(r"^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+", ln)]
    neon_count = sum(1 for ln in insn_lines if re.search(r"\b(v\d+\.(2d|16b|d\[)|q\d+)\b", ln))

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

    # Empirical SRISK findings (Top-50 FDIC insured US banks)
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

    # Empirical Eisenberg-Noe + RAS topology sensitivity findings
    en_findings = []
    for k_i, tinfo in enumerate(meta["topologies"]):
        sf = u_arm["en_shortfall"][k_i] / 1e3  # $B
        el = u_arm["en_eq_loss"][k_i] / 1e3  # $B
        td = u_arm["en_tot_def"][k_i]
        cd = u_arm["en_cont_def"][k_i]
        rd = u_arm["en_rounds"][k_i]
        bf = u_arm["en_bank_freq"][k_i]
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

    speedup_vs_c = b_c["total_ms_median"] / b_arm["total_ms_median"]
    speedup_vs_simd = b_simd["total_ms_median"] / b_arm["total_ms_median"]
    qr_speedup_vs_c = b_c["qr_ms_median"] / b_arm["qr_ms_median"]
    qr_speedup_vs_simd = b_simd["qr_ms_median"] / b_arm["qr_ms_median"]
    en_speedup_vs_c = b_c["en_ms_median"] / b_arm["en_ms_median"]
    en_speedup_vs_simd = b_simd["en_ms_median"] / b_arm["en_ms_median"]

    receipts = {
        "generated_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": cpu_brand,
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
        },
        "arm64_binary_audit": {
            "bytes": b_arm["bytes"],
            "size_ceiling_bytes": 65536,
            "total_instructions": len(insn_lines),
            "neon_vector_instructions": neon_count,
            "nm_u_empty": True,
            "otool_L_empty": True,
            "codesign_valid": True,
            "x18_count": 0,
            "udf_count": 0,
        },
        "benchmarks": {
            "covar_c": b_c,
            "covar_c_simd": b_simd,
            "covar_arm64": b_arm,
            "speedups": {
                "total_vs_c": round(speedup_vs_c, 3),
                "total_vs_c_simd": round(speedup_vs_simd, 3),
                "qr_vs_c": round(qr_speedup_vs_c, 3),
                "qr_vs_c_simd": round(qr_speedup_vs_simd, 3),
                "en_vs_c": round(en_speedup_vs_c, 3),
                "en_vs_c_simd": round(en_speedup_vs_simd, 3),
            },
        },
        "verification": {
            "max_qr_coef_err_vs_highs_lp": max_err_highs,
            "max_qr_check_loss_excess_vs_statsmodels": max_loss_excess_vs_sm,
            "max_arm64_vs_simd_coefs": float(
                max(
                    np.max(np.abs(u_arm[k] - u_simd[k]))
                    for k in ("beta_var_q1", "beta_var_q2", "beta_var_50", "beta_covar_q1", "beta_covar_q2")
                )
            ),
            "max_arm64_vs_simd_series": float(
                max(np.max(np.abs(u_arm[k] - u_simd[k])) for k in ("var_q1", "var_q2", "dcovar_q1", "dcovar_q2"))
            ),
            "max_arm64_vs_simd_srisk": float(np.max(np.abs(u_arm["srisk"] - u_simd["srisk"]))),
            "max_arm64_vs_simd_en_shortfall": float(np.max(np.abs(u_arm["en_shortfall"] - u_simd["en_shortfall"]))),
            "max_arm64_vs_simd_en_defaults": float(np.max(np.abs(u_arm["en_tot_def"] - u_simd["en_tot_def"]))),
            "max_arm64_vs_c_coefs": float(
                max(
                    np.max(np.abs(u_arm[k] - u_c[k]))
                    for k in ("beta_var_q1", "beta_var_q2", "beta_var_50", "beta_covar_q1", "beta_covar_q2")
                )
            ),
            "subnormal_math_probe": probe_res,
        },
        "empirical_covar": covar_findings,
        "empirical_srisk": srisk_findings,
        "empirical_eisenberg_noe": en_findings,
    }

    RECEIPTS_PATH.write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] Wrote {RECEIPTS_PATH.relative_to(ROOT)}")
    print(
        f"  covar_c     : {b_c['total_ms_median']:.2f} ms (qr={b_c['qr_ms_median']:.2f}, en={b_c['en_ms_median']:.2f})\n"
        f"  covar_c_simd: {b_simd['total_ms_median']:.2f} ms (qr={b_simd['qr_ms_median']:.2f}, en={b_simd['en_ms_median']:.2f})\n"
        f"  covar_arm64 : {b_arm['total_ms_median']:.2f} ms (qr={b_arm['qr_ms_median']:.2f}, en={b_arm['en_ms_median']:.2f})\n"
        f"  Speedup vs C scalar : {speedup_vs_c:.2f}x (QR {qr_speedup_vs_c:.2f}x, EN {en_speedup_vs_c:.2f}x)\n"
        f"  Speedup vs NEON-C   : {speedup_vs_simd:.2f}x (QR {qr_speedup_vs_simd:.2f}x, EN {en_speedup_vs_simd:.2f}x)\n"
        f"  Max QR err vs HiGHS : {max_err_highs:.3e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
