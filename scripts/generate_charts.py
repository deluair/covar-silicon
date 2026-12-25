#!/usr/bin/env python3
"""Generate publication-grade matplotlib header (assets/header.jpg) and 4-panel chart (assets/covar_benchmark.png).

Strictly driven by real JSON receipts (results/benchmark_receipts.json) and kernel binary output
(results/out_arm64.bin). Zero hardcoded metrics, zero premature audit stamps.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
META_JSON = ROOT / "data" / "processed" / "dataset_meta.json"
RECEIPTS_JSON = ROOT / "results" / "benchmark_receipts.json"
ARM_OUT = ROOT / "results" / "out_arm64.bin"


def unpack_dcovar_banks(out_bin: Path, meta: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
    raw = out_bin.read_bytes()
    arr = np.frombuffer(raw, dtype="<f8", offset=80)
    s_sec, p_cols, t_obs = int(meta["S"]), int(meta["P"]), int(meta["T"])
    off_coef = s_sec * (3 * p_cols + 2 * (p_cols + 1))
    # Layout after coefs: var_q1(S*T), var_q2(S*T), dcovar_q1(S*T), dcovar_q2(S*T)
    dc05_off = off_coef + 2 * s_sec * t_obs
    dc01_off = off_coef + 3 * s_sec * t_obs
    dc05 = arr[dc05_off : dc05_off + s_sec * t_obs].reshape((s_sec, t_obs))
    dc01 = arr[dc01_off : dc01_off + s_sec * t_obs].reshape((s_sec, t_obs))
    return dc05, dc01


def generate_header(dates_dt: list[dt.datetime], dc05_banks: np.ndarray, dc01_banks: np.ndarray) -> None:
    """Clean editorial banner (assets/header.jpg) with real empirical DeltaCoVaR silhouette."""
    fig = plt.figure(figsize=(16, 5.2), dpi=150, facecolor="#0B1320")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#0B1320")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Subtle radial grid background
    for yv in np.linspace(0.12, 0.88, 7):
        ax.axhline(yv, color="#17243A", linewidth=0.8, zorder=1)
    for xv in np.linspace(0.06, 0.94, 15):
        ax.axvline(xv, color="#17243A", linewidth=0.6, zorder=1)

    # Real empirical US Banking DeltaCoVaR curves rendered cleanly across lower canvas
    ax_plot = fig.add_axes([0.04, 0.08, 0.92, 0.44], facecolor="none")
    x_norm = np.linspace(0.0, 1.0, len(dates_dt))
    ax_plot.fill_between(x_norm, dc01_banks, 0, color="#DC2626", alpha=0.18, zorder=2)
    ax_plot.fill_between(x_norm, dc05_banks, 0, color="#38BDF8", alpha=0.22, zorder=3)
    ax_plot.plot(x_norm, dc01_banks, color="#F87171", linewidth=1.0, alpha=0.85, zorder=4)
    ax_plot.plot(x_norm, dc05_banks, color="#38BDF8", linewidth=1.3, alpha=0.95, zorder=5)
    ax_plot.axhline(0, color="#334155", linewidth=0.9, zorder=1)
    ax_plot.set_xlim(0, 1)
    ax_plot.set_ylim(min(float(np.min(dc01_banks)) * 1.12, -26.0), 1.0)
    ax_plot.axis("off")

    # Subtle interbank clearing topology motif on top-right
    rng = np.random.default_rng(7)
    cx, cy, rad = 0.84, 0.69, 0.16
    angles = np.linspace(0, 2 * math.pi, 18, endpoint=False)
    nx = cx + rad * np.cos(angles) * 0.72
    ny = cy + rad * np.sin(angles) * 1.15
    for i in range(6):
        for j in range(i + 1, 18):
            if j < 6 or rng.random() < 0.35:
                ax.plot([nx[i], nx[j]], [ny[i], ny[j]], color="#38BDF8", alpha=0.14 if j >= 6 else 0.32, lw=0.9, zorder=3)
    ax.scatter(nx[:6], ny[:6], s=55, color="#F59E0B", edgecolor="#0B1320", linewidth=0.8, zorder=5)
    ax.scatter(nx[6:], ny[6:], s=22, color="#38BDF8", alpha=0.75, zorder=4)

    # Clean typography (NO premature audit badges or fake metrics)
    ax.text(0.055, 0.79, "covar-silicon", color="#F8FAFC", fontsize=40, fontweight="bold", family="DejaVu Sans", zorder=6)
    ax.text(
        0.055,
        0.65,
        "Adrian-Brunnermeier CoVaR & \u0394CoVaR  \u00b7  SRISK Capital Shortfall  \u00b7  Eisenberg-Noe Interbank Clearing",
        color="#94A3B8",
        fontsize=14.5,
        family="DejaVu Sans",
        zorder=6,
    )
    ax.text(
        0.055,
        0.55,
        "Standalone Raw Apple Silicon ARM64+NEON Kernel  |  Kenneth French + FRED + FDIC Insured Call Reports",
        color="#38BDF8",
        fontsize=12,
        fontweight="normal",
        family="DejaVu Sans",
        zorder=6,
    )

    out_path = ASSETS_DIR / "header.jpg"
    fig.savefig(out_path, dpi=150, format="jpeg", pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"[ok] Generated {out_path.relative_to(ROOT)} ({out_path.stat().st_size:,} B)")


def generate_benchmark_figure(
    receipts: dict[str, object],
    dates_dt: list[dt.datetime],
    dc05_all: np.ndarray,
    dc01_all: np.ndarray,
) -> None:
    """4-panel empirical + hardware benchmark figure strictly driven by JSON receipts."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(16, 10.8), dpi=200, facecolor="#FFFFFF")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.90, bottom=0.07, hspace=0.33, wspace=0.25)

    hw = receipts["hardware"]
    ds = receipts["dataset"]
    audit = receipts["arm64_binary_audit"]
    fig.suptitle(
        f"covar-silicon: US Systemic Risk & Interbank Contagion on {hw}\n"
        f"Weekly Panel {ds['date_start']} to {ds['date_end']} (T={ds['T_weeks']:,}, B={ds['B_bootstrap']:,})  \u00b7  "
        f"FDIC Insured Top-{ds['N_fdic_banks']} Banks ({receipts['empirical_srisk']['fdic_repdte']})  \u00b7  "
        f"Raw ARM64 Kernel ({audit['bytes']:,} B, {audit['neon_vector_instructions']} NEON insns)",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        y=0.968,
    )

    # --- Panel A: Time-Varying Banking DeltaCoVaR (1990-2026) ---
    ax = axes[0, 0]
    ax.set_facecolor("#F8FAFC")
    dc05_b = dc05_all[0]
    dc01_b = dc01_all[0]
    ax.fill_between(dates_dt, dc01_b, 0, color="#DC2626", alpha=0.14, label="Banks \u0394CoVaR (1%)")
    ax.plot(dates_dt, dc01_b, color="#DC2626", lw=0.85, alpha=0.85)
    ax.fill_between(dates_dt, dc05_b, 0, color="#0284C7", alpha=0.20, label="Banks \u0394CoVaR (5%)")
    ax.plot(dates_dt, dc05_b, color="#0369A1", lw=1.15)
    ax.axhline(0, color="#475569", lw=0.8)

    ep = receipts["empirical_covar"]["Banks"]["episodes_dcovar_q05"]
    annotations = [
        ("GFC 2008", ep["gfc_2008"]["date"], ep["gfc_2008"]["value"], (dt.datetime(2002, 1, 1), -22.5)),
        ("COVID 2020", ep["covid_2020"]["date"], ep["covid_2020"]["value"], (dt.datetime(2012, 6, 1), -23.5)),
        ("SVB 2023", ep["svb_2023"]["date"], ep["svb_2023"]["value"], (dt.datetime(2019, 1, 1), -14.8)),
    ]
    for lbl, dstr, val, xytext in annotations:
        d_ev = dt.datetime.strptime(dstr, "%Y-%m-%d")
        ax.scatter([d_ev], [val], color="#0F172A", s=26, zorder=6)
        ax.annotate(
            f"{lbl}\n{val:.1f}% ({dstr[:7]})",
            xy=(d_ev, val),
            xytext=xytext,
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#FFFFFF", "ec": "#94A3B8", "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.9},
        )

    b_info = receipts["empirical_covar"]["Banks"]
    ax.set_title(
        f"A. Time-Varying US Banking \u0394CoVaR (Mean 5%: {b_info['mean_dcovar_q05']:.2f}%, "
        f"95% Boot CI [{b_info['mean_dcovar_q05_ci95'][0]:.2f}%, {b_info['mean_dcovar_q05_ci95'][1]:.2f}%])",
        fontsize=10.2,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax.set_ylabel("Weekly System Tail Spillover (%)", fontsize=9.5, color="#334155")
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(min(float(np.min(dc01_b)) * 1.12, -28.0), 1.5)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="#FFFFFF")

    # --- Panel B: Top-12 US FDIC-Insured Banks SRISK Capital Shortfall ($B) ---
    ax = axes[0, 1]
    ax.set_facecolor("#F8FAFC")
    sr = receipts["empirical_srisk"]
    top12 = sr["top12_by_srisk"][::-1]

    def clean_bank_label(raw_name: str) -> str:
        s = raw_name.strip()
        replacements = [
            ("NATIONAL ASSOCIATION", "NA"),
            ("NATIONAL ASSN", "NA"),
            ("NATIONAL BANK", "NA"),
            ("BANK&TRUST CO", "BANK & TRUST"),
            ("BANK & TRUST COMPANY", "BANK & TRUST"),
            ("BANK OF NEW YORK MELLON", "BNY MELLON"),
            ("MANUFACTURERS AND TRADERS TRUST CO", "M&T BANK"),
            ("MANUFACTURERS & TRADERS TRUST CO", "M&T BANK"),
            ("THE HUNTINGTON NATIONAL BANK", "HUNTINGTON NA"),
            ("HUNTINGTON NATIONAL BANK", "HUNTINGTON NA"),
            ("CAPITAL ONE, NA", "CAPITAL ONE NA"),
            ("U.S. BANK NA", "US BANK NA"),
            ("GOLDMAN SACHS BANK USA", "GOLDMAN SACHS USA"),
            ("MORGAN STANLEY BANK, NA", "MORGAN STANLEY NA"),
            ("MORGAN STANLEY PRIVATE BANK NA", "MS PRIVATE BANK"),
            ("FIFTH THIRD BANK, NA", "FIFTH THIRD NA"),
            ("CITIZENS BANK, NA", "CITIZENS BANK NA"),
            ("PNC BANK, NA", "PNC BANK NA"),
            ("WELLS FARGO BANK, NA", "WELLS FARGO NA"),
            ("BANK OF AMERICA, NA", "BANK OF AMERICA NA"),
            ("JPMORGAN CHASE BANK, NA", "JPMORGAN CHASE NA"),
            ("JPMORGAN CHASE BANK NA", "JPMORGAN CHASE NA"),
            ("STATE STREET BANK & TRUST", "STATE STREET B&T"),
            ("NORTHERN TRUST COMPANY", "NORTHERN TRUST"),
            ("NORTHERN TRUST CO", "NORTHERN TRUST"),
        ]
        for old, new in replacements:
            s = s.replace(old, new)
        return s.replace("  ", " ").strip()

    labels = [clean_bank_label(b["name"]) for b in top12]
    vals = [b["srisk_usd_b"] for b in top12]
    lrmes_v = [b["lrmes"] * 100.0 for b in top12]
    colors = plt.cm.YlOrRd(np.linspace(0.35, 0.88, len(vals)))
    bars = ax.barh(range(len(vals)), vals, color=colors, edgecolor="#334155", linewidth=0.5)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(labels, fontsize=8.0, color="#1E293B")
    assert len(bars) == len(vals) == len(lrmes_v)
    for bar, v, lr in zip(bars, vals, lrmes_v):
        ax.text(
            v + max(vals) * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"${v:.1f}B (LRMES {lr:.0f}%)",
            va="center",
            fontsize=7.8,
            color="#0F172A",
        )
    ax.set_xlim(0, max(vals) * 1.42)
    ax.set_xlabel("Capital Shortfall Proxy ($ Billions, k=8%, d=40%, Q3 Beta Cutoff)", fontsize=9.2, color="#334155")
    ax.set_title(
        f"B. FDIC Top-12 Insured Banks SRISK (Top-50 Total: USD {sr['total_srisk_usd_b']:.2f}B, "
        f"{sr['positive_srisk_banks']}/{sr['n_banks']} Shortfall > 0)",
        fontsize=10.2,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )

    # --- Panel C: Eisenberg-Noe Clearing & RAS Topology Sensitivity ---
    ax = axes[1, 0]
    ax.set_facecolor("#F8FAFC")
    en_list = receipts["empirical_eisenberg_noe"]
    x_pos = np.arange(len(en_list))
    w = 0.26
    mean_sf = [e["mean_shortfall_usd_b"] for e in en_list]
    p99_sf = [e["p99_shortfall_usd_b"] for e in en_list]
    cont_pct = [e["pct_scenarios_with_contagion"] for e in en_list]

    b1 = ax.bar(x_pos - w / 2, mean_sf, width=w, color="#0284C7", edgecolor="#0F172A", lw=0.6, label="Mean Shortfall ($B)")
    b2 = ax.bar(x_pos + w / 2, p99_sf, width=w, color="#EA580C", edgecolor="#0F172A", lw=0.6, label="99th Pct Shortfall ($B)")
    for bars_g in (b1, b2):
        for bar in bars_g:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + max(p99_sf) * 0.015, f"${h:.1f}B", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(x_pos, cont_pct, color="#7C3AED", marker="D", markersize=7.5, lw=2.0, label="Contagion Freq (% scen)")
    assert len(x_pos) == len(cont_pct) == len(en_list)
    for xp, cp, e in zip(x_pos, cont_pct, en_list):
        ax2.text(
            xp - 0.14,
            cp - 0.85,
            f"{cp:.1f}%\n(max {e['max_contagion_defaults']} def)",
            ha="center",
            va="top",
            fontsize=7.8,
            color="#5B21B6",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.2", "fc": "#F5F3FF", "ec": "#C4B5FD", "alpha": 0.92},
        )

    topo_labels = [f"{e['label'].split(' RAS')[0]}\n(dens={e['density']*100:.1f}%, HHI={e['mean_row_hhi']:.2f})" for e in en_list]
    ax.set_xticks(x_pos)
    ax.set_xticklabels(topo_labels, fontsize=8.4, color="#1E293B")
    ax.set_ylabel("Interbank Clearing Shortfall ($ Billions)", fontsize=9.5, color="#334155")
    ax2.set_ylabel("Scenarios with Round>=2 Contagion (%)", fontsize=9.0, color="#5B21B6")
    ax.set_ylim(0, max(p99_sf) * 1.28)
    ax2.set_ylim(0, max(max(cont_pct) * 1.60, 18.0))
    ax.set_title(
        f"C. Eisenberg-Noe Clearing Across RAS Topologies "
        f"(Pool=${ds['interbank_pool_usd_b']/1e3:.2f}T, {ds['M_scenarios_per_topology']:,} Stylized Shocks/Topo)",
        fontsize=10.0,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, frameon=True, facecolor="#FFFFFF")

    # --- Panel D: Native Apple Silicon Performance Benchmark (CNTVCT_EL0) ---
    ax = axes[1, 1]
    ax.set_facecolor("#F8FAFC")
    bm = receipts["benchmarks"]
    sp = bm["speedups"]
    engines = [
        f"Scalar C\n(-O3 -fno-vec)\n{bm['covar_c']['bytes']/1024:.1f} KB",
        f"Matched NEON-C\n(-O3 <arm_neon.h>)\n{bm['covar_c_simd']['bytes']/1024:.1f} KB",
        f"Raw ARM64+NEON\n(0 libc/libm)\n{bm['covar_arm64']['bytes']/1024:.1f} KB",
    ]
    qr_vals = [bm["covar_c"]["qr_ms_median"], bm["covar_c_simd"]["qr_ms_median"], bm["covar_arm64"]["qr_ms_median"]]
    en_vals = [bm["covar_c"]["srisk_en_ms_median"], bm["covar_c_simd"]["srisk_en_ms_median"], bm["covar_arm64"]["srisk_en_ms_median"]]
    tot_vals = [bm["covar_c"]["total_ms_median"], bm["covar_c_simd"]["total_ms_median"], bm["covar_arm64"]["total_ms_median"]]

    xp = np.arange(3)
    ax.bar(xp, qr_vals, width=0.52, color=["#94A3B8", "#38BDF8", "#059669"], edgecolor="#0F172A", lw=0.7, label="QR CoVaR + 1,000x Bootstrap")
    ax.bar(xp, en_vals, width=0.52, bottom=qr_vals, color=["#475569", "#0369A1", "#047857"], edgecolor="#0F172A", lw=0.7, label="SRISK + 30k Clearing")

    tags = [
        f"{tot_vals[0]:,.0f} ms\n(1.00x)",
        f"{tot_vals[1]:,.0f} ms\n({tot_vals[0]/tot_vals[1]:.2f}x vs C)",
        f"{tot_vals[2]:,.0f} ms\n({sp['total_vs_c']:.2f}x vs C | {sp['total_vs_c_simd']:.2f}x vs NEON-C)",
    ]
    assert len(tot_vals) == len(tags)
    for i, (tv, tg) in enumerate(zip(tot_vals, tags)):
        ax.text(i, tv + max(tot_vals) * 0.025, tg, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0F172A")

    # Inset callout for Stage 3+4 (SRISK + 30k Clearing) sub-benchmark
    ax.text(
        0.44,
        0.65,
        f"SRISK + 30k Clearing\n"
        f"Scalar C : {en_vals[0]:6.1f} ms\n"
        f"NEON-C   : {en_vals[1]:6.1f} ms\n"
        f"ARM64    : {en_vals[2]:6.1f} ms ({sp['srisk_en_vs_c_simd']:.2f}x vs NEON-C)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.9,
        family="DejaVu Sans Mono",
        bbox={"boxstyle": "round,pad=0.45", "fc": "#ECFDF5", "ec": "#10B981", "alpha": 0.96},
    )

    ax.set_xticks(xp)
    ax.set_xticklabels(engines, fontsize=8.6, color="#1E293B")
    ax.set_ylabel("Median Compute Time (ms, CNTVCT_EL0)", fontsize=9.5, color="#334155")
    ax.set_ylim(0, max(tot_vals) * 1.24)
    ax.set_title(
        f"D. Native {hw} Performance (Median of {bm['covar_arm64']['trials']} Interleaved Trials)",
        fontsize=10.2,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="#FFFFFF")

    out_path = ASSETS_DIR / "covar_benchmark.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[ok] Generated {out_path.relative_to(ROOT)} ({out_path.stat().st_size:,} B)")


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    receipts = json.loads(RECEIPTS_JSON.read_text(encoding="utf-8"))
    dc05_all, dc01_all = unpack_dcovar_banks(ARM_OUT, meta)
    dates_dt = [dt.datetime.strptime(d, "%Y-%m-%d") for d in meta["dates"]]
    generate_header(dates_dt, dc05_all[0], dc01_all[0])
    generate_benchmark_figure(receipts, dates_dt, dc05_all, dc01_all)
    return 0


if __name__ == "__main__":
    sys.exit(main())
