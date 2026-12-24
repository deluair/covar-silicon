#!/usr/bin/env python3
"""Prepare canonical binary dataset (data/processed/covar_input.bin) from verified raw primary files.

Primary empirical data (100% public, SHA-256 pinned in data/manifest.json):
  - Kenneth French 49 Industry Portfolios & Fama-French Factors (1990-2026)
  - FRED macro state variables (Adrian-Brunnermeier-style specification)
  - FDIC BankFind Top-50 active insured US banks (Q3 2026, REPDTE:20260930)

Stylized stress-testing grid (deterministic, seeded RNG 20261224):
  - 10,000 synthetic interbank clearing shock scenarios across 3 RAS topologies.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import struct
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
INPUT_BIN = PROC_DIR / "covar_input.bin"
META_JSON = PROC_DIR / "dataset_meta.json"

MAGIC = b"COVR0001"
VERSION = 1
FDIC_REPDTE = "20260930"
SECTORS = ("Banks", "Insur", "RlEst", "Fin")


def parse_french_49_daily(zip_path: Path) -> dict[dt.date, dict[str, float]]:
    """Parse value-weighted daily returns (%) for Banks, Insur, RlEst, Fin."""
    with zipfile.ZipFile(zip_path) as zf:
        lines = zf.read(zf.namelist()[0]).decode("latin1").splitlines()

    hdr_idx = -1
    col_map: dict[str, int] = {}
    for idx, line in enumerate(lines[:30]):
        if "Banks" in line and "Insur" in line:
            hdr_idx = idx
            cols = [c.strip() for c in line.split(",")]
            for sec in SECTORS:
                col_map[sec] = cols.index(sec)
            break
    if hdr_idx < 0:
        raise ValueError("Could not locate 49 Industry Portfolios header")

    out: dict[dt.date, dict[str, float]] = {}
    for line in lines[hdr_idx + 1 :]:
        s = line.strip()
        if not s or not s[0].isdigit():
            if len(out) > 1000:
                break
            continue
        parts = [p.strip() for p in s.split(",")]
        dstr = parts[0]
        if len(dstr) != 8:
            continue
        date_val = dt.date(int(dstr[0:4]), int(dstr[4:6]), int(dstr[6:8]))
        row: dict[str, float] = {}
        valid = True
        for sec, cidx in col_map.items():
            v = float(parts[cidx])
            if v <= -99.0:
                valid = False
                break
            row[sec] = v / 100.0
        if valid:
            out[date_val] = row
    return out


def parse_ff_factors_daily(zip_path: Path) -> dict[dt.date, tuple[float, float]]:
    """Parse daily Mkt-RF and RF (decimal) -> returns (mkt_total, rf)."""
    with zipfile.ZipFile(zip_path) as zf:
        lines = zf.read(zf.namelist()[0]).decode("latin1").splitlines()

    hdr_idx = -1
    for idx, line in enumerate(lines[:20]):
        if "Mkt-RF" in line:
            hdr_idx = idx
            break
    if hdr_idx < 0:
        raise ValueError("Could not locate F-F Factors daily header")

    out: dict[dt.date, tuple[float, float]] = {}
    for line in lines[hdr_idx + 1 :]:
        s = line.strip()
        if not s or not s[0].isdigit():
            if len(out) > 1000:
                break
            continue
        parts = [p.strip() for p in s.split(",")]
        dstr = parts[0]
        if len(dstr) != 8:
            continue
        date_val = dt.date(int(dstr[0:4]), int(dstr[4:6]), int(dstr[6:8]))
        mkt_rf = float(parts[1]) / 100.0
        rf = float(parts[4]) / 100.0
        out[date_val] = (mkt_rf + rf, rf)
    return out


def parse_fred_csv(csv_path: Path) -> dict[dt.date, float]:
    out: dict[dt.date, float] = {}
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 2 or row[1] in ("", "."):
                continue
            y, m, d = row[0].split("-")
            out[dt.date(int(y), int(m), int(d))] = float(row[1])
    return out


def build_weekly_panel() -> dict[str, object]:
    """Construct weekly Friday-to-Friday (ISO week) financial return and lagged macro panel (1990-2026)."""
    ind49 = parse_french_49_daily(RAW_DIR / "49_Industry_Portfolios_Daily_CSV.zip")
    ff = parse_ff_factors_daily(RAW_DIR / "F-F_Research_Data_Factors_daily_CSV.zip")

    vix = parse_fred_csv(RAW_DIR / "fred_VIXCLS.csv")
    dtb3 = parse_fred_csv(RAW_DIR / "fred_DTB3.csv")
    dgs10 = parse_fred_csv(RAW_DIR / "fred_DGS10.csv")
    baa10y = parse_fred_csv(RAW_DIR / "fred_BAA10Y.csv")
    t10y3m = parse_fred_csv(RAW_DIR / "fred_T10Y3M.csv")
    dff = parse_fred_csv(RAW_DIR / "fred_DFF.csv")

    # Group daily trading dates from 1990-01-02 onward by (ISO year, ISO week)
    common_dates = sorted(d for d in ind49 if d in ff and d >= dt.date(1990, 1, 2))
    weeks: dict[tuple[int, int], list[dt.date]] = {}
    for d in common_dates:
        iso = d.isocalendar()
        weeks.setdefault((iso.year, iso.week), []).append(d)

    def lookup_last(series: dict[dt.date, float], dates: list[dt.date], max_back: int = 7) -> float | None:
        end_d = dates[-1]
        for delta in range(max_back + 1):
            cand = end_d - dt.timedelta(days=delta)
            if cand in series:
                return series[cand]
        return None

    weekly_rows: list[dict[str, object]] = []
    for wk_key in sorted(weeks):
        dates = weeks[wk_key]
        if len(dates) < 3:
            continue
        v_vix = lookup_last(vix, dates)
        v_dtb3 = lookup_last(dtb3, dates)
        v_dgs10 = lookup_last(dgs10, dates)
        v_baa = lookup_last(baa10y, dates)
        v_term = lookup_last(t10y3m, dates)
        v_dff = lookup_last(dff, dates)
        if None in (v_vix, v_dtb3, v_dgs10, v_baa, v_term, v_dff):
            continue

        # Compound daily returns within each week (exact geometric weekly return in %)
        sec_rets: dict[str, float] = {}
        for sec in SECTORS:
            prod = 1.0
            for d in dates:
                prod *= 1.0 + ind49[d][sec]
            sec_rets[sec] = (prod - 1.0) * 100.0

        mkt_prod = 1.0
        for d in dates:
            mkt_prod *= 1.0 + ff[d][0]
        mkt_ret = (mkt_prod - 1.0) * 100.0

        # Equal-weighted 4-sector financial system return proxy (Banks, Insur, RlEst, Fin)
        # Note: Kenneth French industry returns are already value-weighted within each sector.
        sys_ret = 0.25 * sum(sec_rets[s] for s in SECTORS)

        weekly_rows.append(
            {
                "date": dates[-1].isoformat(),
                "Banks": sec_rets["Banks"],
                "Insur": sec_rets["Insur"],
                "RlEst": sec_rets["RlEst"],
                "Fin": sec_rets["Fin"],
                "Sys": sys_ret,
                "Mkt": mkt_ret,
                "VIX": float(v_vix),
                "DTB3": float(v_dtb3),
                "DGS10": float(v_dgs10),
                "BAA10Y": float(v_baa),
                "T10Y3M": float(v_term),
                "LiqSpread": float(v_dff) - float(v_dtb3),
                "RlEstEx": sec_rets["RlEst"] - mkt_ret,
            }
        )

    # Construct lagged state matrix M_{t-1} with 7 Adrian-Brunnermeier-style macro state variables:
    #   [1.0, VIX_{t-1}, LiqSpread_{t-1}, dDTB3_{t-1}, T10Y3M_{t-1}, BAA10Y_{t-1}, Mkt_{t-1}, RlEstEx_{t-1}]
    # Differences from Adrian & Brunnermeier (2016) canonical specification:
    #   - VIXCLS replaces rolling realized equity volatility
    #   - DFF - DTB3 replaces TED spread (discontinued Jan 2022)
    #   - Levels of T10Y3M and BAA10Y replace weekly changes in yield-curve slope and credit spread
    # Note: the week of 2001-09-10 (1 trading day due to 9/11 market closure) is excluded by len(dates) >= 3,
    # so 2001-09-21 conditions on 2001-09-07 lagged state variables across a 14-day gap.
    # Starts at index 2 so dDTB3_{t-1} = DTB3_{t-1} - DTB3_{t-2} is exact.
    dates_out: list[str] = []
    m_rows: list[list[float]] = []
    x_sec_cols: list[list[float]] = [[] for _ in SECTORS]
    x_sys: list[float] = []
    mkt_all: list[float] = []

    for idx in range(2, len(weekly_rows)):
        cur = weekly_rows[idx]
        lag1 = weekly_rows[idx - 1]
        lag2 = weekly_rows[idx - 2]
        dates_out.append(str(cur["date"]))
        m_rows.append(
            [
                1.0,
                float(lag1["VIX"]) / 100.0,  # VIX scaled to decimal for numerical conditioning
                float(lag1["LiqSpread"]),  # DFF - DTB3 in percentage points
                float(lag1["DTB3"]) - float(lag2["DTB3"]),  # Weekly change in 3M T-bill (pp)
                float(lag1["T10Y3M"]),  # 10Y - 3M slope (pp)
                float(lag1["BAA10Y"]),  # Baa - 10Y credit spread (pp)
                float(lag1["Mkt"]),  # Lagged weekly market return (%)
                float(lag1["RlEstEx"]),  # Lagged weekly real estate excess return (%)
            ]
        )
        for s_i, sec in enumerate(SECTORS):
            x_sec_cols[s_i].append(float(cur[sec]))
        x_sys.append(float(cur["Sys"]))
        mkt_all.append(float(cur["Mkt"]))

    return {
        "dates": dates_out,
        "M_mat": np.asarray(m_rows, dtype=np.float64),
        "X_sec": np.asarray(x_sec_cols, dtype=np.float64),
        "X_sys": np.asarray(x_sys, dtype=np.float64),
        "Mkt": np.asarray(mkt_all, dtype=np.float64),
        "state_names": [
            "Intercept",
            "VIX_lag",
            "LiqSpread_lag",
            "dDTB3_lag",
            "T10Y3M_lag",
            "BAA10Y_lag",
            "MktRet_lag",
            "RlEstEx_lag",
        ],
    }


def ras_fit(row_sums: np.ndarray, col_sums: np.ndarray, mask: np.ndarray, tol: float = 1e-13, max_iter: int = 10000) -> tuple[np.ndarray, float, int]:
    """Maximum-entropy Iterative Proportional Fitting (RAS) on a binary adjacency mask.

    Finds L >= 0 with support in `mask` such that L.sum(axis=1) == row_sums and L.sum(axis=0) == col_sums.
    """
    mat = mask.astype(np.float64).copy()
    err = float("inf")
    it = 0
    for it in range(1, max_iter + 1):
        rs = mat.sum(axis=1)
        scale_r = np.where(rs > 0.0, row_sums / np.maximum(rs, 1e-300), 0.0)
        mat *= scale_r[:, None]

        cs = mat.sum(axis=0)
        scale_c = np.where(cs > 0.0, col_sums / np.maximum(cs, 1e-300), 0.0)
        mat *= scale_c[None, :]

        err_r = np.max(np.abs(mat.sum(axis=1) - row_sums)) / np.max(row_sums)
        err_c = np.max(np.abs(mat.sum(axis=0) - col_sums)) / np.max(col_sums)
        err = float(max(err_r, err_c))
        if err < tol:
            break
    if err > 1e-9:
        raise RuntimeError(f"RAS failed to converge: relative marginal error={err:.3e}")
    return mat, err, it


def build_fdic_and_interbank(
    banks_ret: np.ndarray,
    mkt_ret: np.ndarray,
    dates: list[str],
) -> dict[str, object]:
    """Load Top-50 active FDIC-insured US banks and reconstruct 3 RAS interbank topologies."""
    fdic_path = RAW_DIR / f"fdic_top50_insured_{FDIC_REPDTE}.json"
    raw = json.loads(fdic_path.read_text(encoding="utf-8"))
    rows = [r["data"] for r in raw["data"]]
    if len(rows) != 50:
        raise ValueError(f"Expected 50 FDIC banks, got {len(rows)}")

    # Strict Q3 2026 cutoff (<= 2026-09-30; last weekly observation 2026-09-25) so October returns
    # never leak into Q3 2026 (REPDTE:20260930) SRISK beta calibration.
    cutoff_iso = f"{FDIC_REPDTE[:4]}-{FDIC_REPDTE[4:6]}-{FDIC_REPDTE[6:8]}"
    q3_mask = np.array([d <= cutoff_iso for d in dates], dtype=bool)
    cutoff_last_date = [d for d in dates if d <= cutoff_iso][-1]
    cov_bm = float(np.cov(banks_ret[q3_mask], mkt_ret[q3_mask], ddof=1)[0, 1])
    var_m = float(np.var(mkt_ret[q3_mask], ddof=1))
    sector_bank_beta = cov_bm / var_m

    # Convert FDIC $ thousands -> $ millions
    names = []
    certs = []
    assets = np.zeros(50, dtype=np.float64)
    equity = np.zeros(50, dtype=np.float64)
    tier1 = np.zeros(50, dtype=np.float64)
    liab = np.zeros(50, dtype=np.float64)
    ib_claims_raw = np.zeros(50, dtype=np.float64)
    ib_liab_raw = np.zeros(50, dtype=np.float64)

    for i, d in enumerate(rows):
        names.append(str(d["NAME"]).strip())
        certs.append(int(d["CERT"]))
        assets[i] = float(d["ASSET"]) / 1e3
        equity[i] = float(d["EQTOT"]) / 1e3
        tier1[i] = float(d["RBCT1"]) / 1e3
        liab[i] = float(d["LIAB"]) / 1e3
        ib_claims_raw[i] = (float(d.get("FREPO") or 0.0) + float(d.get("CHBAL") or 0.0)) / 1e3
        ib_liab_raw[i] = (float(d.get("FREPP") or 0.0) + float(d.get("OTHBRF") or 0.0)) / 1e3

    # Balance-sheet SRISK proxy beta: modulate empirical US Banks sector beta by relative leverage
    # (asset-to-equity ratio relative to Top-50 asset-weighted average leverage), clamped to [0.5, 2.5].
    leverage = assets / np.maximum(equity, 1.0)
    avg_lev = float(np.sum(assets) / np.sum(equity))
    bank_beta = np.clip(sector_bank_beta * np.sqrt(leverage / avg_lev), 0.50, 2.50)

    # Closed-system Top-50 interbank clearing pool:
    # Note: Call Report CHBAL and OTHBRF include external exposures outside the Top-50 network
    # (e.g., Federal Home Loan Bank advances per FFIEC Call Report instructions).
    # We keep nominal obligations p_bar = FREPP + OTHBRF in $M and scale claims ($2.931T) by
    # pool_total / sum(ib_claims_raw) (~0.565) to close the $1.657T obligations pool.
    p_bar = ib_liab_raw.copy()
    pool_total = float(np.sum(p_bar))
    claims_raw_total = float(np.sum(ib_claims_raw))
    claims_scale = pool_total / claims_raw_total
    c_claims = ib_claims_raw * claims_scale

    # Baseline non-interbank operating cash flow so baseline Equity = Tier 1 capital (zero baseline default).
    # Note: because c_claims exceeds tier1 + p_bar for 3 custody banks, e_base is negative for those 3 banks.
    e_base = tier1 + p_bar - c_claims
    neg_e_base_banks = [
        {"name": names[i], "cert": certs[i], "e_base_usd_b": round(float(e_base[i]) / 1e3, 2)}
        for i in range(50)
        if e_base[i] < 0.0
    ]

    n = 50
    # Topology 0: Dense Maximum-Entropy RAS (all i != j, density 100.0% of off-diagonal)
    mask_dense = np.ones((n, n), dtype=np.int8)
    np.fill_diagonal(mask_dense, 0)

    # Topology 1: Medium-Density RAS (64.5% density): Top-16 hub connections + +/- 4 size-rank peers
    mask_med = np.zeros((n, n), dtype=np.int8)
    mask_med[:12, :12] = 1
    for i in range(n):
        # Connect to top 16 banks + +/- 4 nearest size-rank peers
        mask_med[i, :16] = 1
        mask_med[:16, i] = 1
        lo = max(0, i - 4)
        hi = min(n, i + 5)
        mask_med[i, lo:hi] = 1
        mask_med[lo:hi, i] = 1
    np.fill_diagonal(mask_med, 0)

    # Topology 2: Sparse Core-Periphery RAS (26.3% density, Craig & von Peter 2014):
    # Top-6 money-center core fully connected; periphery banks connect exclusively to Top-6 core
    # plus immediate +/- 1 rank regional peer (strongly connected, high hub concentration).
    mask_sparse = np.zeros((n, n), dtype=np.int8)
    mask_sparse[:6, :6] = 1
    for i in range(6, n):
        mask_sparse[i, :6] = 1
        mask_sparse[:6, i] = 1
        if i + 1 < n:
            mask_sparse[i, i + 1] = 1
            mask_sparse[i + 1, i] = 1
    np.fill_diagonal(mask_sparse, 0)

    topo_specs = [
        ("dense_maxent", "Dense MaxEnt RAS (100.0%)", mask_dense),
        ("medium_65", "Medium Density RAS (64.5%)", mask_med),
        ("sparse_core_periph", "Sparse Core-Periphery RAS (26.3%)", mask_sparse),
    ]

    pi_t_list = []
    topo_stats = []
    for key, label, mask in topo_specs:
        l_mat, rel_err, iters = ras_fit(p_bar, c_claims, mask)
        # Relative liability matrix Pi_{ij} = L_{ij} / p_bar_i (row-stochastic)
        pi = l_mat / p_bar[:, None]
        # Verify row-stochasticity strictly
        max_row_err = float(np.max(np.abs(pi.sum(axis=1) - 1.0)))
        if max_row_err > 1e-12:
            raise RuntimeError(f"Pi row-stochasticity error {max_row_err}")
        pi_t_list.append(np.ascontiguousarray(pi.T, dtype=np.float64))
        density = float(mask.sum()) / float(n * (n - 1))
        hhi_rows = float(np.mean(np.sum(pi**2, axis=1)))
        topo_stats.append(
            {
                "key": key,
                "label": label,
                "active_links": int(mask.sum()),
                "density": round(density, 4),
                "mean_row_hhi": round(hhi_rows, 4),
                "ras_rel_marginal_err": rel_err,
                "ras_iters": iters,
            }
        )

    pi_t_all = np.stack(pi_t_list, axis=0)  # (3, 50, 50)

    # Construct 10,000 stylized synthetic stress shock scenarios (M_scen = 10000, exact multiple of 8):
    #   - 0..499    (500):  Single-bank idiosyncratic failure sweep (10 severity levels x 50 banks)
    #   - 500..1499 (1000): Systemic macro haircut (4%-14%) + targeted triple shock among top-15 banks
    #   - 1500..9999 (8500): One-factor Student-t(df=4) correlated macro + idiosyncratic asset shocks
    rng = np.random.default_rng(20261224)
    m_scen = 10000
    shocks = np.zeros((m_scen, n), dtype=np.float64)
    non_ib_assets = np.maximum(assets - c_claims, 1.0)

    # Regime A (0..499): Single-bank severe loss sweeps (1.10x to 3.35x of (Tier 1 + 0.35*p_bar))
    idx = 0
    for sev_idx in range(10):
        mult = 1.1 + 0.25 * sev_idx
        for b in range(n):
            shocks[idx, b] = mult * (tier1[b] + 0.35 * p_bar[b])
            idx += 1

    # Regime B (500..1499): Systemic macro asset write-down (4% to 14%) + 3 targeted top-15 shocks (0.8x-1.6x Tier 1)
    for s in range(500, 1500):
        macro_haircut = rng.uniform(0.04, 0.14)
        shocks[s] = macro_haircut * non_ib_assets
        hit_banks = rng.choice(15, size=3, replace=False)
        for hb in hit_banks:
            shocks[s, hb] += rng.uniform(0.8, 1.6) * tier1[hb]

    # Regime C (1500..9999): One-factor Student-t(df=4) asset-loss model (rho = 0.55),
    # thresholded at 0.5 std with loss fraction clipped to [0%, 22%] of non-interbank assets.
    n_c = m_scen - 1500
    z_sys = rng.standard_t(df=4.0, size=(n_c, 1)) / np.sqrt(2.0)  # unit variance
    z_id = rng.standard_t(df=4.0, size=(n_c, n)) / np.sqrt(2.0)
    rho = 0.55
    latent = np.sqrt(rho) * z_sys + np.sqrt(1.0 - rho) * z_id
    loss_frac = np.clip(0.055 * np.maximum(0.0, latent - 0.5), 0.0, 0.22)
    shocks[1500:] = loss_frac * non_ib_assets[None, :]

    return {
        "names": names,
        "certs": certs,
        "assets": assets,
        "equity": equity,
        "tier1": tier1,
        "liab": liab,
        "bank_beta": bank_beta,
        "sector_bank_beta": sector_bank_beta,
        "srisk_beta_cutoff_date": cutoff_last_date,
        "srisk_beta_obs": int(np.sum(q3_mask)),
        "p_bar": p_bar,
        "c_claims": c_claims,
        "claims_raw_total_m": claims_raw_total,
        "claims_scale_factor": claims_scale,
        "negative_e_base_banks": neg_e_base_banks,
        "e_base": e_base,
        "Pi_T": pi_t_all,
        "shocks": shocks,
        "topo_stats": topo_stats,
        "pool_total_m": pool_total,
    }


def write_input_binary(panel: dict[str, object], fdic: dict[str, object], b_reps: int = 1000, block_len: int = 13) -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    m_mat: np.ndarray = panel["M_mat"]  # (T, P)
    x_sec: np.ndarray = panel["X_sec"]  # (S, T)
    x_sys: np.ndarray = panel["X_sys"]  # (T,)

    t_obs, p_cols = m_mat.shape
    s_sec = x_sec.shape[0]
    n_banks = 50
    k_topos = 3
    m_scen = int(fdic["shocks"].shape[0])

    # Pre-generate deterministic circular block-bootstrap block start indices (B x n_blocks)
    n_blocks = (t_obs + block_len - 1) // block_len
    rng = np.random.default_rng(2026122401)
    boot_starts = rng.integers(0, t_obs, size=(b_reps, n_blocks), dtype=np.uint32)

    tau1 = 0.05
    tau2 = 0.01
    srisk_k = 0.08
    srisk_d = 0.40

    # 80-byte little-endian header: 8 + 10*4 = 48 bytes + 4*8 = 32 bytes (16-byte NEON aligned)
    header = struct.pack(
        "<8sIIIIIIIIIIdddd",
        MAGIC,
        VERSION,
        0,  # flags = 0 (full compute)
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
    assert len(header) == 80, f"Expected 80-byte header, got {len(header)}"

    # Pad boot_starts bytes to 8-byte boundary so all subsequent float64 arrays are 8-byte aligned
    boot_bytes = np.ascontiguousarray(boot_starts, dtype="<u4").tobytes()
    pad_len = (8 - (len(boot_bytes) % 8)) % 8

    chunks = [
        header,
        np.ascontiguousarray(m_mat, dtype="<f8").tobytes(),
        np.ascontiguousarray(x_sec, dtype="<f8").tobytes(),
        np.ascontiguousarray(x_sys, dtype="<f8").tobytes(),
        boot_bytes,
        b"\x00" * pad_len,
        np.ascontiguousarray(fdic["liab"], dtype="<f8").tobytes(),
        np.ascontiguousarray(fdic["equity"], dtype="<f8").tobytes(),
        np.ascontiguousarray(fdic["bank_beta"], dtype="<f8").tobytes(),
        np.ascontiguousarray(fdic["p_bar"], dtype="<f8").tobytes(),
        np.ascontiguousarray(fdic["e_base"], dtype="<f8").tobytes(),
        np.ascontiguousarray(fdic["Pi_T"], dtype="<f8").tobytes(),
        np.ascontiguousarray(fdic["shocks"], dtype="<f8").tobytes(),
    ]
    payload = b"".join(chunks)
    INPUT_BIN.write_bytes(payload)

    meta = {
        "input_bin": "data/processed/covar_input.bin",
        "input_bytes": len(payload),
        "T": t_obs,
        "P": p_cols,
        "S": s_sec,
        "B": b_reps,
        "block_len": block_len,
        "n_blocks": n_blocks,
        "N": n_banks,
        "K_topos": k_topos,
        "M_scen": m_scen,
        "tau1": tau1,
        "tau2": tau2,
        "srisk_k": srisk_k,
        "srisk_d": srisk_d,
        "date_start": panel["dates"][0],
        "date_end": panel["dates"][-1],
        "dates": panel["dates"],
        "sectors": list(SECTORS),
        "state_names": panel["state_names"],
        "fdic_repdte": FDIC_REPDTE,
        "sector_bank_beta": round(float(fdic["sector_bank_beta"]), 6),
        "srisk_beta_cutoff_date": str(fdic["srisk_beta_cutoff_date"]),
        "srisk_beta_obs": int(fdic["srisk_beta_obs"]),
        "interbank_pool_usd_m": round(float(fdic["pool_total_m"]), 2),
        "interbank_claims_raw_usd_m": round(float(fdic["claims_raw_total_m"]), 2),
        "interbank_claims_scale_factor": round(float(fdic["claims_scale_factor"]), 6),
        "negative_e_base_banks": fdic["negative_e_base_banks"],
        "topologies": fdic["topo_stats"],
        "banks": [
            {
                "rank": i + 1,
                "cert": int(fdic["certs"][i]),
                "name": str(fdic["names"][i]),
                "asset_m": round(float(fdic["assets"][i]), 2),
                "equity_m": round(float(fdic["equity"][i]), 2),
                "tier1_m": round(float(fdic["tier1"][i]), 2),
                "liab_m": round(float(fdic["liab"][i]), 2),
                "p_bar_m": round(float(fdic["p_bar"][i]), 2),
                "c_claims_m": round(float(fdic["c_claims"][i]), 2),
                "beta_proxy": round(float(fdic["bank_beta"][i]), 4),
            }
            for i in range(n_banks)
        ],
    }
    META_JSON.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ok] Built {INPUT_BIN.relative_to(ROOT)} ({len(payload):,} B): "
        f"T={t_obs} weeks ({meta['date_start']}..{meta['date_end']}), "
        f"P={p_cols}, S={s_sec}, B={b_reps}, N={n_banks}, K={k_topos}, M={m_scen}"
    )


def main() -> None:
    panel = build_weekly_panel()
    fdic = build_fdic_and_interbank(panel["X_sec"][0], panel["Mkt"], panel["dates"])
    write_input_binary(panel, fdic)


if __name__ == "__main__":
    main()
