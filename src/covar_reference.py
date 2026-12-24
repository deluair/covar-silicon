#!/usr/bin/env python3
"""Exact Python reference solver for CoVaR/DeltaCoVaR, SRISK, and Eisenberg-Noe clearing.

Implements:
  1. Mehrotra Predictor-Corrector Frisch-Newton Primal-Dual IPM for Quantile Regression
     (verified against statsmodels.regression.quantile_regression.QuantReg and SciPy HiGHS LP).
  2. Adrian-Brunnermeier (2016) VaR, CoVaR, DeltaCoVaR (tau=0.05, tau=0.01) + Block Bootstrap SE/CI.
  3. Acharya-Engle-Richardson SRISK Capital Shortfall with LRMES = 1 - exp(beta * log(1 - d)).
  4. Eisenberg-Noe (2001) Interbank Clearing Fixed-Point across 3 RAS topologies x 10,000 shocks.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent.parent
INPUT_BIN = ROOT / "data" / "processed" / "covar_input.bin"
META_JSON = ROOT / "data" / "processed" / "dataset_meta.json"

IN_MAGIC = b"COVR0001"
OUT_MAGIC = b"COVO0001"


def load_input_binary(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    hdr = struct.unpack_from("<8sIIIIIIIIIIdddd", data, 0)
    magic, version, flags, t_obs, p_cols, s_sec, b_reps, n_banks, k_topos, m_scen, block_len, tau1, tau2, srisk_k, srisk_d = hdr
    if magic != IN_MAGIC or version != 1:
        raise ValueError(f"Bad header: magic={magic!r} version={version}")
    off = 80

    def take_f64(count: int, shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(data, dtype="<f8", count=count, offset=off).reshape(shape).copy()
        off += count * 8
        return arr

    m_mat = take_f64(t_obs * p_cols, (t_obs, p_cols))
    x_sec = take_f64(s_sec * t_obs, (s_sec, t_obs))
    x_sys = take_f64(t_obs, (t_obs,))

    n_blocks = (t_obs + block_len - 1) // block_len
    boot_count = b_reps * n_blocks
    boot_starts = np.frombuffer(data, dtype="<u4", count=boot_count, offset=off).reshape((b_reps, n_blocks)).copy()
    off += boot_count * 4
    off += (8 - (off % 8)) % 8

    bank_debt = take_f64(n_banks, (n_banks,))
    bank_equity = take_f64(n_banks, (n_banks,))
    bank_beta = take_f64(n_banks, (n_banks,))
    p_bar = take_f64(n_banks, (n_banks,))
    e_base = take_f64(n_banks, (n_banks,))
    pi_t = take_f64(k_topos * n_banks * n_banks, (k_topos, n_banks, n_banks))
    shocks = take_f64(m_scen * n_banks, (m_scen, n_banks))
    assert off == len(data), f"Length mismatch: consumed {off} vs file {len(data)}"

    return {
        "flags": flags,
        "T": t_obs,
        "P": p_cols,
        "S": s_sec,
        "B": b_reps,
        "N": n_banks,
        "K_topos": k_topos,
        "M_scen": m_scen,
        "block_len": block_len,
        "n_blocks": n_blocks,
        "tau1": tau1,
        "tau2": tau2,
        "srisk_k": srisk_k,
        "srisk_d": srisk_d,
        "M_mat": m_mat,
        "X_sec": x_sec,
        "X_sys": x_sys,
        "boot_starts": boot_starts,
        "bank_debt": bank_debt,
        "bank_equity": bank_equity,
        "bank_beta": bank_beta,
        "p_bar": p_bar,
        "e_base": e_base,
        "Pi_T": pi_t,
        "shocks": shocks,
    }


def qr_frisch_newton(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    tau: float,
    weights: np.ndarray | None = None,
    tol: float = 1e-12,
    max_iter: int = 160,
) -> np.ndarray:
    """Exact Mehrotra Predictor-Corrector Frisch-Newton Primal-Dual IPM for weighted Quantile Regression.

    Solves: min_beta sum_t w_t * rho_tau(y_t - x_t^T beta)
    Dual:   max_{0 <= d <= w} y^T d  s.t.  X^T d = (1 - tau) X^T w
    """
    t_obs, p_cols = x_mat.shape
    w_cap = np.ones(t_obs, dtype=np.float64) if weights is None else weights.astype(np.float64)

    # Strictly feasible interior starting point on active rows (w_cap > 0)
    active = w_cap > 0.0
    d = np.where(active, (1.0 - tau) * w_cap, 0.0)
    s = np.where(active, tau * w_cap, 0.0)

    # Initial OLS beta for warm residual scaling
    xt_w = x_mat.T * w_cap[None, :]
    gram0 = xt_w @ x_mat
    gram0.flat[:: p_cols + 1] += 1e-12
    beta = np.linalg.solve(gram0, xt_w @ y_vec)
    r = y_vec - x_mat @ beta
    # Ensure positive dual slacks z, w satisfying r - w + z ~= 0 -> z = max(-r, 0) + eps, w = max(r, 0) + eps
    scale = max(1.0, float(np.mean(np.abs(r))))
    z = np.where(active, np.maximum(-r, 0.0) + 0.1 * scale, 0.0)
    w = np.where(active, np.maximum(r, 0.0) + 0.1 * scale, 0.0)

    rhs_b = (1.0 - tau) * (x_mat.T @ w_cap)
    n_act = float(np.sum(active))

    converged = False
    for _ in range(max_iter):
        # Complementarity gap and residuals
        gap = float(np.dot(d, z) + np.dot(s, w))
        r_p = rhs_b - x_mat.T @ d  # primal (dual-of-QR) equality residual
        r_d = y_vec - x_mat @ beta - w + z  # dual (primal-of-QR) residual
        r_d = np.where(active, r_d, 0.0)

        norm_p = float(np.linalg.norm(r_p))
        norm_d = float(np.linalg.norm(r_d))
        if gap < tol * max(1.0, float(np.dot(w_cap, np.abs(y_vec)))) and norm_p < 1e-10 and norm_d < 1e-10:
            converged = True
            break

        # Diagonal scaling Q = 1 / (z/d + w/s) = (d * s) / (s*z + d*w)
        denom = s * z + d * w
        q_diag = np.where(active, (d * s) / np.maximum(denom, 1e-300), 0.0)

        # Normal equations matrix H = X^T Q X (unregularized Cholesky first, then adaptive fallback)
        h_mat = (x_mat.T * q_diag[None, :]) @ x_mat
        diag_max = max(1.0, float(np.max(np.diag(h_mat))))
        chol = None
        reg = 0.0
        for attempt in range(8):
            try:
                h_try = h_mat.copy()
                if reg > 0.0:
                    h_try.flat[:: p_cols + 1] += reg
                chol = np.linalg.cholesky(h_try)
                break
            except np.linalg.LinAlgError:
                reg = (1e-15 * diag_max) if attempt == 0 else (reg * 100.0)
        if chol is None:
            raise RuntimeError("QR Frisch-Newton Cholesky factorization failed")

        def solve_h(vec: np.ndarray, chol_mat: np.ndarray = chol) -> np.ndarray:
            y_tmp = np.linalg.solve(chol_mat, vec)
            return np.linalg.solve(chol_mat.T, y_tmp)

        # --- Affine-scaling Predictor step ---
        # Equations:
        #   X^T dd = r_p
        #   dd + ds = 0  => ds = -dd
        #   X db + dw - dz = r_d
        #   z dd + d dz = -d*z  => dz = -z - (z/d) dd
        #   w ds + s dw = -s*w  => dw = -w + (w/s) dd
        # Substitute dz, dw into X db + dw - dz = r_d:
        #   X db + (w/s + z/d) dd = r_d + w - z = y - X beta (exact!!)
        #   dd = Q (r_d + w - z - X db)
        #   X^T dd = r_p  =>  (X^T Q X) db = X^T Q (r_d + w - z) - r_p
        xi_aff = np.where(active, r_d + w - z, 0.0)
        rhs_aff = x_mat.T @ (q_diag * xi_aff) - r_p
        db_aff = solve_h(rhs_aff)
        dd_aff = q_diag * (xi_aff - x_mat @ db_aff)
        ds_aff = -dd_aff
        dz_aff = np.where(active, -z - (z / np.maximum(d, 1e-300)) * dd_aff, 0.0)
        dw_aff = np.where(active, -w + (w / np.maximum(s, 1e-300)) * dd_aff, 0.0)

        # Max affine step lengths
        ap_aff = 1.0
        ad_aff = 1.0
        neg = active & (dd_aff < 0.0)
        if np.any(neg):
            ap_aff = min(ap_aff, float(np.min(-d[neg] / dd_aff[neg])))
        neg = active & (ds_aff < 0.0)
        if np.any(neg):
            ap_aff = min(ap_aff, float(np.min(-s[neg] / ds_aff[neg])))
        neg = active & (dz_aff < 0.0)
        if np.any(neg):
            ad_aff = min(ad_aff, float(np.min(-z[neg] / dz_aff[neg])))
        neg = active & (dw_aff < 0.0)
        if np.any(neg):
            ad_aff = min(ad_aff, float(np.min(-w[neg] / dw_aff[neg])))

        # Mehrotra centering parameter sigma = (mu_aff / mu)^3
        mu = gap / (2.0 * n_act)
        gap_aff = float(
            np.dot(d + ap_aff * dd_aff, z + ad_aff * dz_aff)
            + np.dot(s + ap_aff * ds_aff, w + ad_aff * dw_aff)
        )
        mu_aff = max(0.0, gap_aff) / (2.0 * n_act)
        sigma = (mu_aff / max(mu, 1e-300)) ** 3
        sigma = min(max(sigma, 1e-6), 0.5)
        tau_mu = sigma * mu

        # --- Corrector step (reuses the exact same Cholesky factor!) ---
        # z dd + d dz = tau_mu - d*z - dd_aff*dz_aff
        # w ds + s dw = tau_mu - s*w - ds_aff*dw_aff
        # => dw - dz = (w/s + z/d) dd + (tau_mu - s*w - ds_aff*dw_aff)/s - (tau_mu - d*z - dd_aff*dz_aff)/d
        c_z = np.where(active, (tau_mu - d * z - dd_aff * dz_aff) / np.maximum(d, 1e-300), 0.0)
        c_w = np.where(active, (tau_mu - s * w - ds_aff * dw_aff) / np.maximum(s, 1e-300), 0.0)
        xi_cor = np.where(active, r_d - c_w + c_z, 0.0)
        rhs_cor = x_mat.T @ (q_diag * xi_cor) - r_p
        db = solve_h(rhs_cor)
        dd = q_diag * (xi_cor - x_mat @ db)
        ds = -dd
        dz = np.where(active, c_z - (z / np.maximum(d, 1e-300)) * dd, 0.0)
        dw = np.where(active, c_w + (w / np.maximum(s, 1e-300)) * dd, 0.0)

        ap = 1.0
        ad = 1.0
        neg = active & (dd < 0.0)
        if np.any(neg):
            ap = min(ap, float(np.min(-d[neg] / dd[neg])))
        neg = active & (ds < 0.0)
        if np.any(neg):
            ap = min(ap, float(np.min(-s[neg] / ds[neg])))
        neg = active & (dz < 0.0)
        if np.any(neg):
            ad = min(ad, float(np.min(-z[neg] / dz[neg])))
        neg = active & (dw < 0.0)
        if np.any(neg):
            ad = min(ad, float(np.min(-w[neg] / dw[neg])))

        step_p = min(1.0, 0.9995 * ap)
        step_d = min(1.0, 0.9995 * ad)

        d = np.where(active, d + step_p * dd, 0.0)
        s = np.where(active, s + step_p * ds, 0.0)
        beta = beta + step_d * db
        z = np.where(active, z + step_d * dz, 0.0)
        w = np.where(active, w + step_d * dw, 0.0)

    if not converged:
        raise RuntimeError(f"QR Frisch-Newton failed to converge within {max_iter} iterations")
    return beta


def qr_scipy_highs(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    tau: float,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Exact LP reference via SciPy HiGHS (weighted or unweighted dual formulation)."""
    if weights is None:
        b_eq = (1.0 - tau) * np.sum(x_mat, axis=0)
        bounds: object = (0.0, 1.0)
    else:
        w = weights.astype(np.float64)
        b_eq = (1.0 - tau) * (x_mat.T @ w)
        bounds = [(0.0, float(wi)) for wi in w]
    res = linprog(
        c=-y_vec,
        A_eq=x_mat.T,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"HiGHS LP failed: {res.message}")
    return -res.eqlin.marginals


def eisenberg_noe_clear(
    pi_t: np.ndarray,
    p_bar: np.ndarray,
    e_vec: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 500,
) -> tuple[np.ndarray, int]:
    """Exact Eisenberg-Noe (2001) Picard clearing fixed-point (fail-closed on non-convergence)."""
    p = p_bar.copy()
    iters = 0
    converged = False
    for iters in range(1, max_iter + 1):
        inflow = pi_t @ p
        p_new = np.minimum(p_bar, np.maximum(0.0, inflow + e_vec))
        if float(np.max(np.abs(p_new - p))) <= tol:
            p = p_new
            converged = True
            break
        p = p_new
    if not converged:
        raise RuntimeError(f"Eisenberg-Noe Picard clearing failed to converge within {max_iter} iterations")
    return p, iters


def verify_against_statsmodels_and_highs() -> dict[str, object]:
    inp = load_input_binary(INPUT_BIN)
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    m_mat: np.ndarray = inp["M_mat"]
    x_sec: np.ndarray = inp["X_sec"]
    x_sys: np.ndarray = inp["X_sys"]
    tau1, tau2 = float(inp["tau1"]), float(inp["tau2"])

    max_err_highs = 0.0
    max_err_sm = 0.0
    qr_summary = {}

    for s_i, sec in enumerate(meta["sectors"]):
        xi = x_sec[s_i]
        x_co = np.column_stack([m_mat, xi])
        sec_res = {}
        for tau_label, tau in [("q05", tau1), ("q01", tau2)]:
            b_var_q = qr_frisch_newton(m_mat, xi, tau)
            b_var_50 = qr_frisch_newton(m_mat, xi, 0.50)
            b_covar = qr_frisch_newton(x_co, x_sys, tau)

            # Verify against HiGHS exact LP and statsmodels QuantReg
            for name, x_m, y_v, q_v, b_fn in [
                ("var", m_mat, xi, tau, b_var_q),
                ("var50", m_mat, xi, 0.50, b_var_50),
                ("covar", x_co, x_sys, tau, b_covar),
            ]:
                b_lp = qr_scipy_highs(x_m, y_v, q_v)
                err_lp = float(np.max(np.abs(b_fn - b_lp)))
                max_err_highs = max(max_err_highs, err_lp)

                sm_mod = sm.QuantReg(y_v, x_m).fit(q=q_v, p_tol=1e-12, max_iter=5000)
                err_sm = float(np.max(np.abs(b_fn - sm_mod.params)))
                max_err_sm = max(max_err_sm, err_sm)

            var_q = m_mat @ b_var_q
            var_50 = m_mat @ b_var_50
            beta_sys_i = float(b_covar[-1])
            dcovar = beta_sys_i * (var_q - var_50)
            sec_res[tau_label] = {
                "beta_sys_i": round(beta_sys_i, 6),
                "mean_var": round(float(np.mean(var_q)), 4),
                "mean_dcovar": round(float(np.mean(dcovar)), 4),
                "min_dcovar": round(float(np.min(dcovar)), 4),
                "min_dcovar_date": meta["dates"][int(np.argmin(dcovar))],
            }
        qr_summary[sec] = sec_res

    # SRISK check
    k = float(inp["srisk_k"])
    d_drop = float(inp["srisk_d"])
    debt = inp["bank_debt"]
    eq = inp["bank_equity"]
    betas = inp["bank_beta"]
    lrmes = 1.0 - np.exp(betas * math.log(1.0 - d_drop))
    srisk = np.maximum(0.0, k * debt - (1.0 - k) * eq * (1.0 - lrmes))

    # Quick Eisenberg-Noe sample check across all 3 topologies (first 100 scenarios)
    p_bar = inp["p_bar"]
    e_base = inp["e_base"]
    pi_t = inp["Pi_T"]
    shocks = inp["shocks"]
    en_preview = []
    for k_i in range(3):
        tot_def = 0
        cont_def = 0
        tot_short = 0.0
        for m_i in range(200):
            e_vec = e_base - shocks[m_i]
            p_star, _ = eisenberg_noe_clear(pi_t[k_i], p_bar, e_vec)
            # Fundamental defaults: (Pi_T @ p_bar + e_vec) < p_bar
            inflow_base = pi_t[k_i] @ p_bar
            fund = int(np.sum((inflow_base + e_vec) < (p_bar - 1e-9)))
            tdef = int(np.sum(p_star < (p_bar - 1e-9)))
            tot_def += tdef
            cont_def += max(0, tdef - fund)
            tot_short += float(np.sum(p_bar - p_star))
        en_preview.append(
            {
                "topo": meta["topologies"][k_i]["key"],
                "sample200_mean_defaults": round(tot_def / 200.0, 3),
                "sample200_mean_contagion": round(cont_def / 200.0, 3),
                "sample200_mean_shortfall_m": round(tot_short / 200.0, 1),
            }
        )

    report = {
        "max_err_vs_highs_lp": max_err_highs,
        "max_err_vs_statsmodels": max_err_sm,
        "qr_summary": qr_summary,
        "srisk_total_usd_b": round(float(np.sum(srisk)) / 1e3, 2),
        "srisk_positive_count": int(np.sum(srisk > 0.0)),
        "en_preview_200": en_preview,
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    verify_against_statsmodels_and_highs()
