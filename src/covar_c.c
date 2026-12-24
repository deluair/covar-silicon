#include "covar_common.h"

/*
 * Fair Scalar C Baseline (-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize)
 * Identical algorithm, compaction, tolerances, hardening, and CNTVCT_EL0 boundaries
 * as covar_c_simd and dist/covar_arm64.
 */

typedef struct {
    double *X_col;  /* [P_max][T_pad] column-major active design matrix */
    double *XQ_col; /* [P_max][T_pad] Q[t] * X_col[j][t] */
    double *y_act;  /* [T_pad] */
    double *w_act;  /* [T_pad] */
    double *d;
    double *s;
    double *z;
    double *w;
    double *r_d;
    double *q_diag;
    double *xi;
    double *dd_aff;
    double *dz_aff;
    double *dw_aff;
    double *xb;
    double *w_full; /* [T] multiplicity scratch for bootstrap */
    /* Eisenberg-Noe 8-scenario tile scratch */
    double *p_cur;  /* [N * 8] */
    double *p_nxt;  /* [N * 8] */
    double *e_tile; /* [N * 8] */
    double *inflow_base; /* [N] */
} Scratch;

static int qr_frisch_newton_col(
    const double *X_col, /* [p][t_stride] */
    const double *y_vec,
    const double *w_cap,
    uint32_t t_act,
    uint32_t t_stride,
    uint32_t p,
    double tau,
    double *beta_out,
    Scratch *sc
) {
    double *XQ = sc->XQ_col;
    double *d = sc->d;
    double *s = sc->s;
    double *z = sc->z;
    double *w = sc->w;
    double *r_d = sc->r_d;
    double *q_diag = sc->q_diag;
    double *xi = sc->xi;
    double *dd_aff = sc->dd_aff;
    double *dz_aff = sc->dz_aff;
    double *dw_aff = sc->dw_aff;
    double *xb = sc->xb;

    double H[144], L[144];
    double rhs_b[16], r_p[16], rhs[16], db[16], beta[16];

    /* 1. Initial OLS warm-start: H0 = X^T diag(w_cap) X, rhs0 = X^T (w_cap * y) */
    for (uint32_t j = 0; j < p; ++j) {
        const double *xj = X_col + (size_t)j * t_stride;
        double *xqj = XQ + (size_t)j * t_stride;
        double sum_w = 0.0;
        double sum_wy = 0.0;
        for (uint32_t t = 0; t < t_act; ++t) {
            double xw = xj[t] * w_cap[t];
            xqj[t] = xw;
            sum_w += xw;
            sum_wy += xw * y_vec[t];
        }
        rhs_b[j] = (1.0 - tau) * sum_w;
        rhs[j] = sum_wy;
    }

    for (uint32_t j = 0; j < p; ++j) {
        const double *xqj = XQ + (size_t)j * t_stride;
        for (uint32_t k = j; k < p; ++k) {
            const double *xk = X_col + (size_t)k * t_stride;
            double acc = 0.0;
            for (uint32_t t = 0; t < t_act; ++t) {
                acc += xqj[t] * xk[t];
            }
            H[j * p + k] = acc;
            H[k * p + j] = acc;
        }
    }
    if (!cholesky_factor(H, L, p)) return 0;
    cholesky_solve(L, rhs, beta, p);

    /* Compute initial residuals r = y - X beta and scale */
    double abs_r_sum = 0.0;
    double y_norm = 0.0;
    for (uint32_t t = 0; t < t_act; ++t) {
        double pred = 0.0;
        for (uint32_t j = 0; j < p; ++j) {
            pred += X_col[(size_t)j * t_stride + t] * beta[j];
        }
        double rt = y_vec[t] - pred;
        xb[t] = rt;
        abs_r_sum += fabs(rt);
        y_norm += w_cap[t] * fabs(y_vec[t]);
    }
    if (y_norm < 1.0) y_norm = 1.0;
    double scale = abs_r_sum / (double)t_act;
    if (scale < 1.0) scale = 1.0;

    for (uint32_t t = 0; t < t_act; ++t) {
        double wc = w_cap[t];
        d[t] = (1.0 - tau) * wc;
        s[t] = tau * wc;
        double rt = xb[t];
        z[t] = (rt < 0.0 ? -rt : 0.0) + 0.5 * scale;
        w[t] = (rt > 0.0 ? rt : 0.0) + 0.5 * scale;
    }

    const double tol_gap = 1e-13 * y_norm;
    const double tol_res = 1e-11 * y_norm;
    const double inv_2n = 1.0 / (2.0 * (double)t_act);

    int converged = 0;
    for (int iter = 0; iter < 160; ++iter) {
        /* 2. Residuals, complementarity gap, and diagonal scaling Q */
        double gap = 0.0;
        double norm_d2 = 0.0;
        for (uint32_t t = 0; t < t_act; ++t) {
            double pred = 0.0;
            for (uint32_t j = 0; j < p; ++j) {
                pred += X_col[(size_t)j * t_stride + t] * beta[j];
            }
            double rdt = y_vec[t] - pred - w[t] + z[t];
            r_d[t] = rdt;
            norm_d2 += rdt * rdt;
            gap += d[t] * z[t] + s[t] * w[t];

            double denom = s[t] * z[t] + d[t] * w[t];
            if (denom < 1e-300) denom = 1e-300;
            double qv = (d[t] * s[t]) / denom;
            if (qv > 1e14) qv = 1e14;
            q_diag[t] = qv;
            xi[t] = rdt + w[t] - z[t];
        }

        double norm_p2 = 0.0;
        for (uint32_t j = 0; j < p; ++j) {
            const double *xj = X_col + (size_t)j * t_stride;
            double *xqj = XQ + (size_t)j * t_stride;
            double xtd = 0.0;
            double rhs_j = 0.0;
            for (uint32_t t = 0; t < t_act; ++t) {
                double xjt = xj[t];
                double qx = q_diag[t] * xjt;
                xqj[t] = qx;
                xtd += xjt * d[t];
                rhs_j += qx * xi[t];
            }
            double rpj = rhs_b[j] - xtd;
            r_p[j] = rpj;
            norm_p2 += rpj * rpj;
            rhs[j] = rhs_j - rpj;
        }

        if (gap < tol_gap && norm_p2 < tol_res * tol_res && norm_d2 < tol_res * tol_res) {
            converged = 1;
            break;
        }

        /* 3. Weighted Gram matrix H = XQ * X^T (upper triangle) */
        for (uint32_t j = 0; j < p; ++j) {
            const double *xqj = XQ + (size_t)j * t_stride;
            for (uint32_t k = j; k < p; ++k) {
                const double *xk = X_col + (size_t)k * t_stride;
                double acc = 0.0;
                for (uint32_t t = 0; t < t_act; ++t) {
                    acc += xqj[t] * xk[t];
                }
                H[j * p + k] = acc;
                H[k * p + j] = acc;
            }
        }
        if (!cholesky_factor(H, L, p)) return 0;
        cholesky_solve(L, rhs, db, p);

        /* 4. Affine predictor direction + max step lengths */
        double ap_aff = 1.0, ad_aff = 1.0;
        for (uint32_t t = 0; t < t_act; ++t) {
            double xdb = 0.0;
            for (uint32_t j = 0; j < p; ++j) {
                xdb += X_col[(size_t)j * t_stride + t] * db[j];
            }
            double dd = q_diag[t] * (xi[t] - xdb);
            double ds = -dd;
            double dt_v = d[t] > 1e-300 ? d[t] : 1e-300;
            double st_v = s[t] > 1e-300 ? s[t] : 1e-300;
            double dz = -z[t] - (z[t] / dt_v) * dd;
            double dw = -w[t] + (w[t] / st_v) * dd;
            dd_aff[t] = dd;
            dz_aff[t] = dz;
            dw_aff[t] = dw;

            if (dd < 0.0) {
                double ratio = -d[t] / dd;
                if (ratio < ap_aff) ap_aff = ratio;
            }
            if (ds < 0.0) {
                double ratio = -s[t] / ds;
                if (ratio < ap_aff) ap_aff = ratio;
            }
            if (dz < 0.0) {
                double ratio = -z[t] / dz;
                if (ratio < ad_aff) ad_aff = ratio;
            }
            if (dw < 0.0) {
                double ratio = -w[t] / dw;
                if (ratio < ad_aff) ad_aff = ratio;
            }
        }

        double gap_aff = 0.0;
        for (uint32_t t = 0; t < t_act; ++t) {
            double d_a = d[t] + ap_aff * dd_aff[t];
            double s_a = s[t] - ap_aff * dd_aff[t];
            double z_a = z[t] + ad_aff * dz_aff[t];
            double w_a = w[t] + ad_aff * dw_aff[t];
            gap_aff += d_a * z_a + s_a * w_a;
        }
        double mu = gap * inv_2n;
        double mu_aff = (gap_aff > 0.0 ? gap_aff : 0.0) * inv_2n;
        double ratio_mu = mu_aff / (mu > 1e-300 ? mu : 1e-300);
        double sigma = ratio_mu * ratio_mu * ratio_mu;
        if (sigma < 1e-5) sigma = 1e-5;
        if (sigma > 0.5) sigma = 0.5;
        double tau_mu = sigma * mu;

        /* 5. Corrector RHS (reuses Cholesky factor L and XQ!) */
        for (uint32_t t = 0; t < t_act; ++t) {
            double dt_v = d[t] > 1e-300 ? d[t] : 1e-300;
            double st_v = s[t] > 1e-300 ? s[t] : 1e-300;
            double cz = (tau_mu - d[t] * z[t] - dd_aff[t] * dz_aff[t]) / dt_v;
            double cw = (tau_mu - s[t] * w[t] + dd_aff[t] * dw_aff[t]) / st_v;
            dz_aff[t] = cz; /* reuse buffer for cz */
            dw_aff[t] = cw; /* reuse buffer for cw */
            xi[t] = r_d[t] - cw + cz;
        }
        for (uint32_t j = 0; j < p; ++j) {
            const double *xqj = XQ + (size_t)j * t_stride;
            double acc = 0.0;
            for (uint32_t t = 0; t < t_act; ++t) {
                acc += xqj[t] * xi[t];
            }
            rhs[j] = acc - r_p[j];
        }
        cholesky_solve(L, rhs, db, p);

        double ap = 1.0, ad = 1.0;
        for (uint32_t t = 0; t < t_act; ++t) {
            double xdb = 0.0;
            for (uint32_t j = 0; j < p; ++j) {
                xdb += X_col[(size_t)j * t_stride + t] * db[j];
            }
            double dd = q_diag[t] * (xi[t] - xdb);
            double ds = -dd;
            double dt_v = d[t] > 1e-300 ? d[t] : 1e-300;
            double st_v = s[t] > 1e-300 ? s[t] : 1e-300;
            double dz = dz_aff[t] - (z[t] / dt_v) * dd;
            double dw = dw_aff[t] + (w[t] / st_v) * dd;
            dd_aff[t] = dd;
            dz_aff[t] = dz;
            dw_aff[t] = dw;

            if (dd < 0.0) {
                double ratio = -d[t] / dd;
                if (ratio < ap) ap = ratio;
            }
            if (ds < 0.0) {
                double ratio = -s[t] / ds;
                if (ratio < ap) ap = ratio;
            }
            if (dz < 0.0) {
                double ratio = -z[t] / dz;
                if (ratio < ad) ad = ratio;
            }
            if (dw < 0.0) {
                double ratio = -w[t] / dw;
                if (ratio < ad) ad = ratio;
            }
        }

        double step_p = 0.99 * ap;
        if (step_p > 1.0) step_p = 1.0;
        double step_d = 0.99 * ad;
        if (step_d > 1.0) step_d = 1.0;

        for (uint32_t t = 0; t < t_act; ++t) {
            d[t] += step_p * dd_aff[t];
            s[t] -= step_p * dd_aff[t];
            z[t] += step_d * dz_aff[t];
            w[t] += step_d * dw_aff[t];
        }
        for (uint32_t j = 0; j < p; ++j) {
            beta[j] += step_d * db[j];
        }
    }

    if (!converged) return 0;
    for (uint32_t j = 0; j < p; ++j) {
        beta_out[j] = beta[j];
    }
    return 1;
}

static int run_eisenberg_noe_scalar(
    const ParsedInput *inp,
    double *out_shortfall,
    double *out_eq_loss,
    double *out_tot_def,
    double *out_cont_def,
    double *out_rounds,
    double *out_bank_freq,
    Scratch *sc
) {
    const uint32_t N = inp->hdr.N;
    const uint32_t K = inp->hdr.K_topos;
    const uint32_t M = inp->hdr.M_scen;
    const double *p_bar = inp->p_bar;
    const double *e_base = inp->e_base;
    const double *shocks = inp->shocks;

    double *p_cur = sc->p_cur;
    double *p_nxt = sc->p_nxt;
    double *e_tile = sc->e_tile;
    double *inflow_base = sc->inflow_base;

    for (uint32_t k = 0; k < K; ++k) {
        const double *pt = inp->Pi_T + (size_t)k * N * N;
        double *sf_k = out_shortfall + (size_t)k * M;
        double *el_k = out_eq_loss + (size_t)k * M;
        double *td_k = out_tot_def + (size_t)k * M;
        double *cd_k = out_cont_def + (size_t)k * M;
        double *rd_k = out_rounds + (size_t)k * M;
        double *bf_k = out_bank_freq + (size_t)k * N;

        for (uint32_t i = 0; i < N; ++i) {
            bf_k[i] = 0.0;
            double acc = 0.0;
            const double *row = pt + (size_t)i * N;
            for (uint32_t j = 0; j < N; ++j) acc += row[j] * p_bar[j];
            inflow_base[i] = acc;
        }

        for (uint32_t m0 = 0; m0 < M; m0 += 8) {
            /* Pack 8 scenarios into [N][8] */
            for (uint32_t i = 0; i < N; ++i) {
                double pb = p_bar[i];
                double eb = e_base[i];
                for (uint32_t lane = 0; lane < 8; ++lane) {
                    p_cur[(size_t)i * 8 + lane] = pb;
                    e_tile[(size_t)i * 8 + lane] = eb - shocks[(size_t)(m0 + lane) * N + i];
                }
            }

            uint32_t active_mask = 0xFFU;
            uint32_t iters_lane[8] = {0, 0, 0, 0, 0, 0, 0, 0};

            for (uint32_t it = 1; it <= 500; ++it) {
                double max_diff[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (uint32_t i = 0; i < N; ++i) {
                    const double *row = pt + (size_t)i * N;
                    double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (uint32_t j = 0; j < N; ++j) {
                        double pij = row[j];
                        const double *pj = p_cur + (size_t)j * 8;
                        for (uint32_t lane = 0; lane < 8; ++lane) {
                            acc[lane] += pij * pj[lane];
                        }
                    }
                    double pb = p_bar[i];
                    for (uint32_t lane = 0; lane < 8; ++lane) {
                        double v = acc[lane] + e_tile[(size_t)i * 8 + lane];
                        if (v < 0.0) v = 0.0;
                        if (v > pb) v = pb;
                        double diff = fabs(v - p_cur[(size_t)i * 8 + lane]);
                        if (diff > max_diff[lane]) max_diff[lane] = diff;
                        p_nxt[(size_t)i * 8 + lane] = v;
                    }
                }
                double *tmp = p_cur;
                p_cur = p_nxt;
                p_nxt = tmp;

                uint32_t next_mask = 0;
                for (uint32_t lane = 0; lane < 8; ++lane) {
                    if (active_mask & (1U << lane)) {
                        iters_lane[lane] = it;
                        if (max_diff[lane] > 1e-12) {
                            next_mask |= (1U << lane);
                        }
                    }
                }
                active_mask = next_mask;
                if (active_mask == 0) break;
            }
            if (active_mask != 0) return 0;

            /* Recompute final inflow for equity loss & summary accounting */
            double sf[8] = {0}, el[8] = {0}, td[8] = {0}, fd[8] = {0};
            for (uint32_t i = 0; i < N; ++i) {
                const double *row = pt + (size_t)i * N;
                double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (uint32_t j = 0; j < N; ++j) {
                    double pij = row[j];
                    const double *pj = p_cur + (size_t)j * 8;
                    for (uint32_t lane = 0; lane < 8; ++lane) {
                        acc[lane] += pij * pj[lane];
                    }
                }
                double pb = p_bar[i];
                double eq0 = inflow_base[i] + e_base[i] - pb;
                for (uint32_t lane = 0; lane < 8; ++lane) {
                    double ps = p_cur[(size_t)i * 8 + lane];
                    double ev = e_tile[(size_t)i * 8 + lane];
                    sf[lane] += (pb - ps);
                    double eq_post = acc[lane] + ev - pb;
                    if (eq_post < 0.0) eq_post = 0.0;
                    double loss = eq0 - eq_post;
                    if (loss > 0.0) el[lane] += loss;
                    if (ps < pb - 1e-9) {
                        td[lane] += 1.0;
                        bf_k[i] += 1.0;
                    }
                    if (inflow_base[i] + ev < pb - 1e-9) {
                        fd[lane] += 1.0;
                    }
                }
            }
            for (uint32_t lane = 0; lane < 8; ++lane) {
                uint32_t m = m0 + lane;
                sf_k[m] = sf[lane];
                el_k[m] = el[lane];
                td_k[m] = td[lane];
                cd_k[m] = td[lane] > fd[lane] ? (td[lane] - fd[lane]) : 0.0;
                rd_k[m] = (double)iters_lane[lane];
            }
        }
        double inv_m = 1.0 / (double)M;
        for (uint32_t i = 0; i < N; ++i) bf_k[i] *= inv_m;
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 3) return EXIT_ARGS;

    HardenedIO io;
    int rc = hardened_read_input(argv[1], &io);
    if (rc != EXIT_OK) return rc;

    ParsedInput inp;
    rc = parse_and_validate_input(io.in_buf, io.in_size, &inp);
    if (rc != EXIT_OK) {
        munmap(io.in_buf, io.in_map_size);
        return rc;
    }

    rc = hardened_open_output(argv[2], &io);
    if (rc != EXIT_OK) {
        munmap(io.in_buf, io.in_map_size);
        return rc;
    }

    const CovarInHeader *h = &inp.hdr;
    size_t n_out_f64 = compute_output_payload_doubles(h);
    size_t out_bytes = sizeof(CovarOutHeader) + n_out_f64 * sizeof(double);
    size_t pg = 16384;
    size_t out_map = (out_bytes + pg - 1) & ~(pg - 1);
    uint8_t *out_buf = (uint8_t *)mmap(NULL, out_map, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_buf == MAP_FAILED) {
        munmap(io.in_buf, io.in_map_size);
        close(io.out_fd);
        return EXIT_MMAP;
    }
    /* Pre-touch output buffer (matched across all 3 engines) */
    for (size_t off = 0; off < out_bytes; off += 4096) out_buf[off] = 0;

    CovarOutHeader *oh = (CovarOutHeader *)out_buf;
    memcpy(oh->magic, COVAR_OUT_MAGIC, 8);
    oh->version = COVAR_VERSION;
    oh->flags = h->flags;
    oh->S = h->S;
    oh->P = h->P;
    oh->B = h->B;
    oh->N = h->N;
    oh->K_topos = h->K_topos;
    oh->M_scen = h->M_scen;
    oh->cntfrq_hz = read_cntfrq();
    oh->reserved = 0;

    double *out_f64 = (double *)(out_buf + sizeof(CovarOutHeader));

    if (h->flags == 1U) {
        uint64_t t0 = read_cntvct();
        for (uint32_t i = 0; i < h->N; ++i) {
            out_f64[i] = covar_exp_safe(inp.probe_a[i]);
            out_f64[h->N + i] = covar_log_safe(inp.probe_b[i]);
        }
        uint64_t t1 = read_cntvct();
        oh->compute_ticks = t1 - t0;
        oh->qr_ticks = 0;
        oh->en_ticks = 0;
        if (!check_all_finite(out_f64, n_out_f64)) {
            munmap(out_buf, out_map);
            munmap(io.in_buf, io.in_map_size);
            close(io.out_fd);
            return EXIT_OUTPUT_NONFINITE;
        }
        rc = hardened_write_and_close(&io, out_buf, out_bytes);
        munmap(out_buf, out_map);
        munmap(io.in_buf, io.in_map_size);
        return rc;
    }

    /* Allocate and pre-touch private scratch workspace BEFORE timed compute */
    uint32_t T = h->T, P = h->P, S = h->S, B = h->B, N = h->N, K = h->K_topos, M = h->M_scen;
    uint32_t T_stride = (T + 3U) & ~3U;
    uint32_t P_max = P + 1U;
    size_t scratch_f64 = 2ULL * P_max * T_stride + 14ULL * T_stride + 3ULL * N * 8ULL + N;
    size_t scratch_bytes = scratch_f64 * sizeof(double);
    size_t scratch_map = (scratch_bytes + pg - 1) & ~(pg - 1);
    double *scratch_mem = (double *)mmap(NULL, scratch_map, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch_mem == MAP_FAILED) {
        munmap(out_buf, out_map);
        munmap(io.in_buf, io.in_map_size);
        close(io.out_fd);
        return EXIT_MMAP;
    }
    for (size_t off = 0; off < scratch_bytes; off += 4096) ((uint8_t *)scratch_mem)[off] = 0;

    Scratch sc;
    double *sp = scratch_mem;
    sc.X_col  = sp; sp += (size_t)P_max * T_stride;
    sc.XQ_col = sp; sp += (size_t)P_max * T_stride;
    sc.y_act  = sp; sp += T_stride;
    sc.w_act  = sp; sp += T_stride;
    sc.d      = sp; sp += T_stride;
    sc.s      = sp; sp += T_stride;
    sc.z      = sp; sp += T_stride;
    sc.w      = sp; sp += T_stride;
    sc.r_d    = sp; sp += T_stride;
    sc.q_diag = sp; sp += T_stride;
    sc.xi     = sp; sp += T_stride;
    sc.dd_aff = sp; sp += T_stride;
    sc.dz_aff = sp; sp += T_stride;
    sc.dw_aff = sp; sp += T_stride;
    sc.xb     = sp; sp += T_stride;
    sc.w_full = sp; sp += T_stride;
    sc.p_cur  = sp; sp += (size_t)N * 8ULL;
    sc.p_nxt  = sp; sp += (size_t)N * 8ULL;
    sc.e_tile = sp; sp += (size_t)N * 8ULL;
    sc.inflow_base = sp;

    /* Partition output arrays */
    double *ptr = out_f64;
    double *beta_var_q1   = ptr; ptr += (size_t)S * P;
    double *beta_var_q2   = ptr; ptr += (size_t)S * P;
    double *beta_var_50   = ptr; ptr += (size_t)S * P;
    double *beta_covar_q1 = ptr; ptr += (size_t)S * (P + 1U);
    double *beta_covar_q2 = ptr; ptr += (size_t)S * (P + 1U);
    double *var_q1        = ptr; ptr += (size_t)S * T;
    double *var_q2        = ptr; ptr += (size_t)S * T;
    double *dcovar_q1     = ptr; ptr += (size_t)S * T;
    double *dcovar_q2     = ptr; ptr += (size_t)S * T;
    double *boot_dcovar   = ptr; ptr += (size_t)S * B;
    double *boot_beta_sys = ptr; ptr += (size_t)S * B;
    double *out_lrmes     = ptr; ptr += N;
    double *out_srisk     = ptr; ptr += N;
    double *en_shortfall  = ptr; ptr += (size_t)K * M;
    double *en_eq_loss    = ptr; ptr += (size_t)K * M;
    double *en_tot_def    = ptr; ptr += (size_t)K * M;
    double *en_cont_def   = ptr; ptr += (size_t)K * M;
    double *en_rounds     = ptr; ptr += (size_t)K * M;
    double *en_bank_freq  = ptr;

    /* === TIMED COMPUTE REGION START === */
    uint64_t t_start = read_cntvct();

    /* Stage 1: Point-estimate Adrian-Brunnermeier (2016) VaR, CoVaR, DeltaCoVaR */
    for (uint32_t t = 0; t < T; ++t) sc.w_act[t] = 1.0;
    for (uint32_t j = 0; j < P; ++j) {
        double *col = sc.X_col + (size_t)j * T_stride;
        for (uint32_t t = 0; t < T; ++t) col[t] = inp.M_mat[(size_t)t * P + j];
    }

    for (uint32_t s_i = 0; s_i < S; ++s_i) {
        const double *xi_sec = inp.X_sec + (size_t)s_i * T;
        double *bv1 = beta_var_q1 + (size_t)s_i * P;
        double *bv2 = beta_var_q2 + (size_t)s_i * P;
        double *bv5 = beta_var_50 + (size_t)s_i * P;
        double *bc1 = beta_covar_q1 + (size_t)s_i * (P + 1U);
        double *bc2 = beta_covar_q2 + (size_t)s_i * (P + 1U);

        int ok = 1;
        ok &= qr_frisch_newton_col(sc.X_col, xi_sec, sc.w_act, T, T_stride, P, h->tau1, bv1, &sc);
        ok &= qr_frisch_newton_col(sc.X_col, xi_sec, sc.w_act, T, T_stride, P, h->tau2, bv2, &sc);
        ok &= qr_frisch_newton_col(sc.X_col, xi_sec, sc.w_act, T, T_stride, P, 0.50,    bv5, &sc);

        double *col_xi = sc.X_col + (size_t)P * T_stride;
        for (uint32_t t = 0; t < T; ++t) col_xi[t] = xi_sec[t];
        ok &= qr_frisch_newton_col(sc.X_col, inp.X_sys, sc.w_act, T, T_stride, P + 1U, h->tau1, bc1, &sc);
        ok &= qr_frisch_newton_col(sc.X_col, inp.X_sys, sc.w_act, T, T_stride, P + 1U, h->tau2, bc2, &sc);
        if (!ok) {
            munmap(scratch_mem, scratch_map);
            munmap(out_buf, out_map);
            munmap(io.in_buf, io.in_map_size);
            close(io.out_fd);
            return EXIT_OUTPUT_NONFINITE;
        }

        double *vq1 = var_q1 + (size_t)s_i * T;
        double *vq2 = var_q2 + (size_t)s_i * T;
        double *dc1 = dcovar_q1 + (size_t)s_i * T;
        double *dc2 = dcovar_q2 + (size_t)s_i * T;
        double bsys1 = bc1[P];
        double bsys2 = bc2[P];

        for (uint32_t t = 0; t < T; ++t) {
            double v1 = 0.0, v2 = 0.0, v5 = 0.0;
            const double *mr = inp.M_mat + (size_t)t * P;
            for (uint32_t j = 0; j < P; ++j) {
                double mv = mr[j];
                v1 += mv * bv1[j];
                v2 += mv * bv2[j];
                v5 += mv * bv5[j];
            }
            vq1[t] = v1;
            vq2[t] = v2;
            dc1[t] = bsys1 * (v1 - v5);
            dc2[t] = bsys2 * (v2 - v5);
        }
    }

    double mean_m[16];
    for (uint32_t j = 0; j < P; ++j) {
        double acc = 0.0;
        for (uint32_t t = 0; t < T; ++t) acc += inp.M_mat[(size_t)t * P + j];
        mean_m[j] = acc / (double)T;
    }

    /* Stage 2: Circular Block Bootstrap (B replications across all S sectors at tau1) */
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t t = 0; t < T; ++t) sc.w_full[t] = 0.0;
        const uint32_t *starts = inp.boot_starts + (size_t)b * inp.n_blocks;
        uint32_t filled = 0;
        for (uint32_t blk = 0; blk < inp.n_blocks && filled < T; ++blk) {
            uint32_t st = starts[blk];
            for (uint32_t k = 0; k < h->block_len && filled < T; ++k) {
                uint32_t pos = st + k;
                if (pos >= T) pos -= T;
                sc.w_full[pos] += 1.0;
                filled++;
            }
        }

        /* Compact active rows (w_full[t] > 0) into X_col[0..P-1] */
        uint32_t t_act = 0;
        for (uint32_t t = 0; t < T; ++t) {
            if (sc.w_full[t] > 0.0) {
                sc.w_act[t_act] = sc.w_full[t];
                for (uint32_t j = 0; j < P; ++j) {
                    sc.X_col[(size_t)j * T_stride + t_act] = inp.M_mat[(size_t)t * P + j];
                }
                sc.y_act[t_act] = inp.X_sys[t];
                t_act++;
            }
        }

        for (uint32_t s_i = 0; s_i < S; ++s_i) {
            const double *xi_sec = inp.X_sec + (size_t)s_i * T;
            double *col_xi = sc.X_col + (size_t)P * T_stride;
            uint32_t idx = 0;
            for (uint32_t t = 0; t < T; ++t) {
                if (sc.w_full[t] > 0.0) {
                    col_xi[idx++] = xi_sec[t];
                }
            }
            double bv1[16], bv5[16], bc1[16];
            int ok = 1;
            ok &= qr_frisch_newton_col(sc.X_col, col_xi, sc.w_act, t_act, T_stride, P, h->tau1, bv1, &sc);
            ok &= qr_frisch_newton_col(sc.X_col, col_xi, sc.w_act, t_act, T_stride, P, 0.50,    bv5, &sc);
            ok &= qr_frisch_newton_col(sc.X_col, sc.y_act, sc.w_act, t_act, T_stride, P + 1U, h->tau1, bc1, &sc);
            if (!ok) {
                munmap(scratch_mem, scratch_map);
                munmap(out_buf, out_map);
                munmap(io.in_buf, io.in_map_size);
                close(io.out_fd);
                return EXIT_OUTPUT_NONFINITE;
            }

            double mean_diff = 0.0;
            for (uint32_t j = 0; j < P; ++j) mean_diff += mean_m[j] * (bv1[j] - bv5[j]);
            boot_beta_sys[(size_t)s_i * B + b] = bc1[P];
            boot_dcovar[(size_t)s_i * B + b] = bc1[P] * mean_diff;
        }
    }
    uint64_t t_mid = read_cntvct();

    /* Stage 3: SRISK Capital Shortfall (Acharya-Engle-Richardson) */
    double log_1md = covar_log_safe(1.0 - h->srisk_d);
    double k_pr = h->srisk_k;
    for (uint32_t i = 0; i < N; ++i) {
        double lrm = 1.0 - covar_exp_safe(inp.bank_beta[i] * log_1md);
        double sr = k_pr * inp.bank_debt[i] - (1.0 - k_pr) * inp.bank_equity[i] * (1.0 - lrm);
        if (sr < 0.0) sr = 0.0;
        out_lrmes[i] = lrm;
        out_srisk[i] = sr;
    }

    /* Stage 4: Eisenberg-Noe Interbank Clearing across K_topos x M_scen */
    if (!run_eisenberg_noe_scalar(
        &inp, en_shortfall, en_eq_loss, en_tot_def, en_cont_def, en_rounds, en_bank_freq, &sc
    )) {
        munmap(scratch_mem, scratch_map);
        munmap(out_buf, out_map);
        munmap(io.in_buf, io.in_map_size);
        close(io.out_fd);
        return EXIT_OUTPUT_NONFINITE;
    }

    uint64_t t_end = read_cntvct();
    /* === TIMED COMPUTE REGION END === */

    oh->compute_ticks = t_end - t_start;
    oh->qr_ticks = t_mid - t_start;
    oh->en_ticks = t_end - t_mid;

    /* Post-compute finiteness guard on EVERY output scalar/array */
    if (!check_all_finite(out_f64, n_out_f64)) {
        munmap(scratch_mem, scratch_map);
        munmap(out_buf, out_map);
        munmap(io.in_buf, io.in_map_size);
        close(io.out_fd);
        return EXIT_OUTPUT_NONFINITE;
    }

    rc = hardened_write_and_close(&io, out_buf, out_bytes);
    munmap(scratch_mem, scratch_map);
    munmap(out_buf, out_map);
    munmap(io.in_buf, io.in_map_size);
    return rc;
}
