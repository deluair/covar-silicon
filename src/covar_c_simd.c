#include "covar_common.h"
#include <arm_neon.h>

/*
 * 100% Fair Kernel-Matched NEON-C SIMD Baseline (-O3 -mcpu=native with <arm_neon.h>)
 *
 * Implements the EXACT same microkernel architecture as dist/covar_arm64:
 *   1. Register-blocked 4x4 FP64 NEON SYRK/GEMM Gram builder (16 accumulators)
 *   2. Fused single-pass FP64 NEON GEMV (specialized P==8 and P==9 + general path)
 *   3. 4-column fused XQ / r_p / rhs streaming pass
 *   4. Vectorized branchless FP64 NEON primal/dual step-length reductions
 *   5. 4x8 FP64 register-blocked Eisenberg-Noe clearing microkernel (j+2 unrolled,
 *      indexed-lane vfmaq_laneq_f64, zero dup broadcasts)
 *   6. Identical convergence caps (QR 160 iters, EN 500 iters, fail-closed),
 *      hardened deferred-open I/O, pre-touched buffers, and CNTVCT_EL0 boundaries.
 */

typedef struct {
    double *X_col;  /* [P_max][T_stride] */
    double *XQ_col; /* [P_max][T_stride] */
    double *y_act;
    double *w_act;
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
    double *w_full;
    double *p_cur;  /* [N * 8] */
    double *p_nxt;  /* [N * 8] */
    double *e_tile; /* [N * 8] */
    double *inflow_base;
} Scratch;

static inline double hsum2(float64x2_t v) {
    return vgetq_lane_f64(v, 0) + vgetq_lane_f64(v, 1);
}

static inline double hmin2(float64x2_t v) {
    double a = vgetq_lane_f64(v, 0);
    double b = vgetq_lane_f64(v, 1);
    return a < b ? a : b;
}

static inline double dot_neon(const double *restrict a, const double *restrict b, uint32_t n) {
    float64x2_t s0 = vdupq_n_f64(0.0);
    float64x2_t s1 = vdupq_n_f64(0.0);
    float64x2_t s2 = vdupq_n_f64(0.0);
    float64x2_t s3 = vdupq_n_f64(0.0);
    uint32_t t = 0;
    for (; t + 8 <= n; t += 8) {
        s0 = vfmaq_f64(s0, vld1q_f64(a + t),     vld1q_f64(b + t));
        s1 = vfmaq_f64(s1, vld1q_f64(a + t + 2), vld1q_f64(b + t + 2));
        s2 = vfmaq_f64(s2, vld1q_f64(a + t + 4), vld1q_f64(b + t + 4));
        s3 = vfmaq_f64(s3, vld1q_f64(a + t + 6), vld1q_f64(b + t + 6));
    }
    s0 = vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3));
    for (; t + 2 <= n; t += 2) {
        s0 = vfmaq_f64(s0, vld1q_f64(a + t), vld1q_f64(b + t));
    }
    double acc = hsum2(s0);
    if (t < n) acc += a[t] * b[t];
    return acc;
}

/* Fused single-pass FP64 NEON GEMV: out[t] = sum_{j=0}^{p-1} X_col[j][t] * beta[j] */
static void gemv_x_beta_neon(
    const double *restrict X_col,
    const double *restrict beta,
    double *restrict out,
    uint32_t t_act,
    uint32_t t_stride,
    uint32_t p
) {
    if (p == 8U) {
        const double *c0 = X_col + (size_t)0 * t_stride;
        const double *c1 = X_col + (size_t)1 * t_stride;
        const double *c2 = X_col + (size_t)2 * t_stride;
        const double *c3 = X_col + (size_t)3 * t_stride;
        const double *c4 = X_col + (size_t)4 * t_stride;
        const double *c5 = X_col + (size_t)5 * t_stride;
        const double *c6 = X_col + (size_t)6 * t_stride;
        const double *c7 = X_col + (size_t)7 * t_stride;
        float64x2_t b01 = vld1q_f64(beta + 0);
        float64x2_t b23 = vld1q_f64(beta + 2);
        float64x2_t b45 = vld1q_f64(beta + 4);
        float64x2_t b67 = vld1q_f64(beta + 6);
        uint32_t t = 0;
        for (; t + 4 <= t_act; t += 4) {
            float64x2_t a0 = vmulq_laneq_f64(vld1q_f64(c0 + t),     b01, 0);
            float64x2_t a1 = vmulq_laneq_f64(vld1q_f64(c0 + t + 2), b01, 0);
            a0 = vfmaq_laneq_f64(a0, vld1q_f64(c1 + t),     b01, 1);
            a1 = vfmaq_laneq_f64(a1, vld1q_f64(c1 + t + 2), b01, 1);
            a0 = vfmaq_laneq_f64(a0, vld1q_f64(c2 + t),     b23, 0);
            a1 = vfmaq_laneq_f64(a1, vld1q_f64(c2 + t + 2), b23, 0);
            a0 = vfmaq_laneq_f64(a0, vld1q_f64(c3 + t),     b23, 1);
            a1 = vfmaq_laneq_f64(a1, vld1q_f64(c3 + t + 2), b23, 1);
            a0 = vfmaq_laneq_f64(a0, vld1q_f64(c4 + t),     b45, 0);
            a1 = vfmaq_laneq_f64(a1, vld1q_f64(c4 + t + 2), b45, 0);
            a0 = vfmaq_laneq_f64(a0, vld1q_f64(c5 + t),     b45, 1);
            a1 = vfmaq_laneq_f64(a1, vld1q_f64(c5 + t + 2), b45, 1);
            a0 = vfmaq_laneq_f64(a0, vld1q_f64(c6 + t),     b67, 0);
            a1 = vfmaq_laneq_f64(a1, vld1q_f64(c6 + t + 2), b67, 0);
            a0 = vfmaq_laneq_f64(a0, vld1q_f64(c7 + t),     b67, 1);
            a1 = vfmaq_laneq_f64(a1, vld1q_f64(c7 + t + 2), b67, 1);
            vst1q_f64(out + t,     a0);
            vst1q_f64(out + t + 2, a1);
        }
        for (; t < t_act; ++t) {
            out[t] = c0[t] * beta[0] + c1[t] * beta[1] + c2[t] * beta[2] + c3[t] * beta[3]
                   + c4[t] * beta[4] + c5[t] * beta[5] + c6[t] * beta[6] + c7[t] * beta[7];
        }
        return;
    }

    if (p == 9U) {
        const double *c0 = X_col + (size_t)0 * t_stride;
        const double *c1 = X_col + (size_t)1 * t_stride;
        const double *c2 = X_col + (size_t)2 * t_stride;
        const double *c3 = X_col + (size_t)3 * t_stride;
        const double *c4 = X_col + (size_t)4 * t_stride;
        const double *c5 = X_col + (size_t)5 * t_stride;
        const double *c6 = X_col + (size_t)6 * t_stride;
        const double *c7 = X_col + (size_t)7 * t_stride;
        const double *c8 = X_col + (size_t)8 * t_stride;
        float64x2_t b01 = vld1q_f64(beta + 0);
        float64x2_t b23 = vld1q_f64(beta + 2);
        float64x2_t b45 = vld1q_f64(beta + 4);
        float64x2_t b67 = vld1q_f64(beta + 6);
        float64x2_t b88 = vdupq_n_f64(beta[8]);
        uint32_t t = 0;
        for (; t + 4 <= t_act; t += 4) {
            float64x2_t a0 = vmulq_laneq_f64(vld1q_f64(c0 + t),     b01, 0);
            float64x2_t a1 = vmulq_laneq_f64(vld1q_f64(c0 + t + 2), b01, 0);
            a0 = vfmaq_laneq_f64(a0, vld1q_f64(c1 + t),     b01, 1);
            a1 = vfmaq_laneq_f64(a1, vld1q_f64(c1 + t + 2), b01, 1);
            a0 = vfmaq_laneq_f64(a0, vld1q_f64(c2 + t),     b23, 0);
            a1 = vfmaq_laneq_f64(a1, vld1q_f64(c2 + t + 2), b23, 0);
            a0 = vfmaq_laneq_f64(a0, vld1q_f64(c3 + t),     b23, 1);
            a1 = vfmaq_laneq_f64(a1, vld1q_f64(c3 + t + 2), b23, 1);
            a0 = vfmaq_laneq_f64(a0, vld1q_f64(c4 + t),     b45, 0);
            a1 = vfmaq_laneq_f64(a1, vld1q_f64(c4 + t + 2), b45, 0);
            a0 = vfmaq_laneq_f64(a0, vld1q_f64(c5 + t),     b45, 1);
            a1 = vfmaq_laneq_f64(a1, vld1q_f64(c5 + t + 2), b45, 1);
            a0 = vfmaq_laneq_f64(a0, vld1q_f64(c6 + t),     b67, 0);
            a1 = vfmaq_laneq_f64(a1, vld1q_f64(c6 + t + 2), b67, 0);
            a0 = vfmaq_laneq_f64(a0, vld1q_f64(c7 + t),     b67, 1);
            a1 = vfmaq_laneq_f64(a1, vld1q_f64(c7 + t + 2), b67, 1);
            a0 = vfmaq_f64(a0, vld1q_f64(c8 + t),     b88);
            a1 = vfmaq_f64(a1, vld1q_f64(c8 + t + 2), b88);
            vst1q_f64(out + t,     a0);
            vst1q_f64(out + t + 2, a1);
        }
        for (; t < t_act; ++t) {
            out[t] = c0[t] * beta[0] + c1[t] * beta[1] + c2[t] * beta[2] + c3[t] * beta[3]
                   + c4[t] * beta[4] + c5[t] * beta[5] + c6[t] * beta[6] + c7[t] * beta[7]
                   + c8[t] * beta[8];
        }
        return;
    }

    /* General P single-pass 4-double-wide NEON path */
    uint32_t t = 0;
    for (; t + 4 <= t_act; t += 4) {
        float64x2_t a0 = vdupq_n_f64(0.0);
        float64x2_t a1 = vdupq_n_f64(0.0);
        for (uint32_t j = 0; j < p; ++j) {
            const double *xj = X_col + (size_t)j * t_stride;
            float64x2_t bj = vdupq_n_f64(beta[j]);
            a0 = vfmaq_f64(a0, vld1q_f64(xj + t),     bj);
            a1 = vfmaq_f64(a1, vld1q_f64(xj + t + 2), bj);
        }
        vst1q_f64(out + t,     a0);
        vst1q_f64(out + t + 2, a1);
    }
    for (; t < t_act; ++t) {
        double acc = 0.0;
        for (uint32_t j = 0; j < p; ++j) acc += X_col[(size_t)j * t_stride + t] * beta[j];
        out[t] = acc;
    }
}

/* 4x4 diagonal symmetric tile of H = XQ * X^T (10 unique upper-triangle dots in ONE pass) */
static inline void gram_diag_4x4(
    const double *restrict XQ_blk,
    const double *restrict X_blk,
    double *restrict H,
    uint32_t row0,
    uint32_t t_act,
    uint32_t t_stride,
    uint32_t p
) {
    const double *q0 = XQ_blk + (size_t)0 * t_stride;
    const double *q1 = XQ_blk + (size_t)1 * t_stride;
    const double *q2 = XQ_blk + (size_t)2 * t_stride;
    const double *q3 = XQ_blk + (size_t)3 * t_stride;
    const double *x0 = X_blk  + (size_t)0 * t_stride;
    const double *x1 = X_blk  + (size_t)1 * t_stride;
    const double *x2 = X_blk  + (size_t)2 * t_stride;
    const double *x3 = X_blk  + (size_t)3 * t_stride;

    float64x2_t c00 = vdupq_n_f64(0.0), c01 = vdupq_n_f64(0.0), c02 = vdupq_n_f64(0.0), c03 = vdupq_n_f64(0.0);
    float64x2_t c11 = vdupq_n_f64(0.0), c12 = vdupq_n_f64(0.0), c13 = vdupq_n_f64(0.0);
    float64x2_t c22 = vdupq_n_f64(0.0), c23 = vdupq_n_f64(0.0), c33 = vdupq_n_f64(0.0);

    uint32_t t = 0;
    for (; t + 2 <= t_act; t += 2) {
        float64x2_t vq0 = vld1q_f64(q0 + t);
        float64x2_t vq1 = vld1q_f64(q1 + t);
        float64x2_t vq2 = vld1q_f64(q2 + t);
        float64x2_t vq3 = vld1q_f64(q3 + t);
        float64x2_t vx0 = vld1q_f64(x0 + t);
        float64x2_t vx1 = vld1q_f64(x1 + t);
        float64x2_t vx2 = vld1q_f64(x2 + t);
        float64x2_t vx3 = vld1q_f64(x3 + t);

        c00 = vfmaq_f64(c00, vq0, vx0);
        c01 = vfmaq_f64(c01, vq0, vx1);
        c02 = vfmaq_f64(c02, vq0, vx2);
        c03 = vfmaq_f64(c03, vq0, vx3);
        c11 = vfmaq_f64(c11, vq1, vx1);
        c12 = vfmaq_f64(c12, vq1, vx2);
        c13 = vfmaq_f64(c13, vq1, vx3);
        c22 = vfmaq_f64(c22, vq2, vx2);
        c23 = vfmaq_f64(c23, vq2, vx3);
        c33 = vfmaq_f64(c33, vq3, vx3);
    }
    double d00 = hsum2(c00), d01 = hsum2(c01), d02 = hsum2(c02), d03 = hsum2(c03);
    double d11 = hsum2(c11), d12 = hsum2(c12), d13 = hsum2(c13);
    double d22 = hsum2(c22), d23 = hsum2(c23), d33 = hsum2(c33);
    if (t < t_act) {
        d00 += q0[t] * x0[t]; d01 += q0[t] * x1[t]; d02 += q0[t] * x2[t]; d03 += q0[t] * x3[t];
        d11 += q1[t] * x1[t]; d12 += q1[t] * x2[t]; d13 += q1[t] * x3[t];
        d22 += q2[t] * x2[t]; d23 += q2[t] * x3[t]; d33 += q3[t] * x3[t];
    }

    uint32_t r0 = row0, r1 = row0 + 1, r2 = row0 + 2, r3 = row0 + 3;
    H[r0 * p + r0] = d00; H[r0 * p + r1] = d01; H[r0 * p + r2] = d02; H[r0 * p + r3] = d03;
    H[r1 * p + r0] = d01; H[r1 * p + r1] = d11; H[r1 * p + r2] = d12; H[r1 * p + r3] = d13;
    H[r2 * p + r0] = d02; H[r2 * p + r1] = d12; H[r2 * p + r2] = d22; H[r2 * p + r3] = d23;
    H[r3 * p + r0] = d03; H[r3 * p + r1] = d13; H[r3 * p + r2] = d23; H[r3 * p + r3] = d33;
}

/* 4x4 off-diagonal symmetric tile of H = XQ[row0..row0+3] * X[col0..col0+3]^T (16 accumulators) */
static inline void gram_offdiag_4x4(
    const double *restrict XQ_blk,
    const double *restrict X_blk,
    double *restrict H,
    uint32_t row0,
    uint32_t col0,
    uint32_t t_act,
    uint32_t t_stride,
    uint32_t p
) {
    const double *q0 = XQ_blk + (size_t)0 * t_stride;
    const double *q1 = XQ_blk + (size_t)1 * t_stride;
    const double *q2 = XQ_blk + (size_t)2 * t_stride;
    const double *q3 = XQ_blk + (size_t)3 * t_stride;
    const double *x0 = X_blk  + (size_t)0 * t_stride;
    const double *x1 = X_blk  + (size_t)1 * t_stride;
    const double *x2 = X_blk  + (size_t)2 * t_stride;
    const double *x3 = X_blk  + (size_t)3 * t_stride;

    float64x2_t c00 = vdupq_n_f64(0.0), c01 = vdupq_n_f64(0.0), c02 = vdupq_n_f64(0.0), c03 = vdupq_n_f64(0.0);
    float64x2_t c10 = vdupq_n_f64(0.0), c11 = vdupq_n_f64(0.0), c12 = vdupq_n_f64(0.0), c13 = vdupq_n_f64(0.0);
    float64x2_t c20 = vdupq_n_f64(0.0), c21 = vdupq_n_f64(0.0), c22 = vdupq_n_f64(0.0), c23 = vdupq_n_f64(0.0);
    float64x2_t c30 = vdupq_n_f64(0.0), c31 = vdupq_n_f64(0.0), c32 = vdupq_n_f64(0.0), c33 = vdupq_n_f64(0.0);

    uint32_t t = 0;
    for (; t + 2 <= t_act; t += 2) {
        float64x2_t vq0 = vld1q_f64(q0 + t);
        float64x2_t vq1 = vld1q_f64(q1 + t);
        float64x2_t vq2 = vld1q_f64(q2 + t);
        float64x2_t vq3 = vld1q_f64(q3 + t);
        float64x2_t vx0 = vld1q_f64(x0 + t);
        float64x2_t vx1 = vld1q_f64(x1 + t);
        float64x2_t vx2 = vld1q_f64(x2 + t);
        float64x2_t vx3 = vld1q_f64(x3 + t);

        c00 = vfmaq_f64(c00, vq0, vx0); c01 = vfmaq_f64(c01, vq0, vx1);
        c02 = vfmaq_f64(c02, vq0, vx2); c03 = vfmaq_f64(c03, vq0, vx3);
        c10 = vfmaq_f64(c10, vq1, vx0); c11 = vfmaq_f64(c11, vq1, vx1);
        c12 = vfmaq_f64(c12, vq1, vx2); c13 = vfmaq_f64(c13, vq1, vx3);
        c20 = vfmaq_f64(c20, vq2, vx0); c21 = vfmaq_f64(c21, vq2, vx1);
        c22 = vfmaq_f64(c22, vq2, vx2); c23 = vfmaq_f64(c23, vq2, vx3);
        c30 = vfmaq_f64(c30, vq3, vx0); c31 = vfmaq_f64(c31, vq3, vx1);
        c32 = vfmaq_f64(c32, vq3, vx2); c33 = vfmaq_f64(c33, vq3, vx3);
    }

    double m[4][4] = {
        {hsum2(c00), hsum2(c01), hsum2(c02), hsum2(c03)},
        {hsum2(c10), hsum2(c11), hsum2(c12), hsum2(c13)},
        {hsum2(c20), hsum2(c21), hsum2(c22), hsum2(c23)},
        {hsum2(c30), hsum2(c31), hsum2(c32), hsum2(c33)},
    };
    if (t < t_act) {
        double qv[4] = {q0[t], q1[t], q2[t], q3[t]};
        double xv[4] = {x0[t], x1[t], x2[t], x3[t]};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                m[i][j] += qv[i] * xv[j];
    }
    for (uint32_t i = 0; i < 4; ++i) {
        for (uint32_t j = 0; j < 4; ++j) {
            H[(row0 + i) * p + (col0 + j)] = m[i][j];
            H[(col0 + j) * p + (row0 + i)] = m[i][j];
        }
    }
}

/* 4x4 Register-Blocked Symmetric Gram H = XQ * X^T (exact counterpart of Lgram_sym_4x4) */
static void gram_sym_4x4_neon(
    const double *restrict XQ_col,
    const double *restrict X_col,
    double *restrict H,
    uint32_t t_act,
    uint32_t t_stride,
    uint32_t p
) {
    uint32_t j = 0;
    for (; j + 4 <= p; j += 4) {
        gram_diag_4x4(XQ_col + (size_t)j * t_stride, X_col + (size_t)j * t_stride, H, j, t_act, t_stride, p);
        uint32_t k = j + 4;
        for (; k + 4 <= p; k += 4) {
            gram_offdiag_4x4(XQ_col + (size_t)j * t_stride, X_col + (size_t)k * t_stride, H, j, k, t_act, t_stride, p);
        }
        /* Remaining tail columns k..p-1 against 4 rows j..j+3 in one pass per tail col */
        for (; k < p; ++k) {
            const double *q0 = XQ_col + (size_t)(j + 0) * t_stride;
            const double *q1 = XQ_col + (size_t)(j + 1) * t_stride;
            const double *q2 = XQ_col + (size_t)(j + 2) * t_stride;
            const double *q3 = XQ_col + (size_t)(j + 3) * t_stride;
            const double *xk = X_col  + (size_t)k * t_stride;
            float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0), a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
            uint32_t t = 0;
            for (; t + 2 <= t_act; t += 2) {
                float64x2_t vxk = vld1q_f64(xk + t);
                a0 = vfmaq_f64(a0, vld1q_f64(q0 + t), vxk);
                a1 = vfmaq_f64(a1, vld1q_f64(q1 + t), vxk);
                a2 = vfmaq_f64(a2, vld1q_f64(q2 + t), vxk);
                a3 = vfmaq_f64(a3, vld1q_f64(q3 + t), vxk);
            }
            double s0 = hsum2(a0), s1 = hsum2(a1), s2 = hsum2(a2), s3 = hsum2(a3);
            if (t < t_act) {
                double xkt = xk[t];
                s0 += q0[t] * xkt; s1 += q1[t] * xkt; s2 += q2[t] * xkt; s3 += q3[t] * xkt;
            }
            H[(j + 0) * p + k] = H[k * p + (j + 0)] = s0;
            H[(j + 1) * p + k] = H[k * p + (j + 1)] = s1;
            H[(j + 2) * p + k] = H[k * p + (j + 2)] = s2;
            H[(j + 3) * p + k] = H[k * p + (j + 3)] = s3;
        }
    }
    /* Tail rows j..p-1 */
    for (; j < p; ++j) {
        const double *xqj = XQ_col + (size_t)j * t_stride;
        for (uint32_t k = j; k < p; ++k) {
            double acc = dot_neon(xqj, X_col + (size_t)k * t_stride, t_act);
            H[j * p + k] = H[k * p + j] = acc;
        }
    }
}

static int qr_frisch_newton_neon(
    const double *restrict X_col,
    const double *restrict y_vec,
    const double *restrict w_cap,
    uint32_t t_act,
    uint32_t t_stride,
    uint32_t p,
    double tau,
    double *restrict beta_out,
    Scratch *restrict sc
) {
    double *restrict XQ = sc->XQ_col;
    double *restrict d = sc->d;
    double *restrict s = sc->s;
    double *restrict z = sc->z;
    double *restrict w = sc->w;
    double *restrict r_d = sc->r_d;
    double *restrict q_diag = sc->q_diag;
    double *restrict xi = sc->xi;
    double *restrict dd_aff = sc->dd_aff;
    double *restrict dz_aff = sc->dz_aff;
    double *restrict dw_aff = sc->dw_aff;
    double *restrict xb = sc->xb;

    double H[144], L[144];
    double rhs_b[16], r_p[16], rhs[16], db[16], beta[16];

    /* 1. Initial OLS warm-start */
    for (uint32_t j = 0; j < p; ++j) {
        const double *xj = X_col + (size_t)j * t_stride;
        double *xqj = XQ + (size_t)j * t_stride;
        float64x2_t sw = vdupq_n_f64(0.0);
        float64x2_t swy = vdupq_n_f64(0.0);
        uint32_t t = 0;
        for (; t + 2 <= t_act; t += 2) {
            float64x2_t xv = vld1q_f64(xj + t);
            float64x2_t wv = vld1q_f64(w_cap + t);
            float64x2_t xw = vmulq_f64(xv, wv);
            vst1q_f64(xqj + t, xw);
            sw = vaddq_f64(sw, xw);
            swy = vfmaq_f64(swy, xw, vld1q_f64(y_vec + t));
        }
        double sum_w = hsum2(sw);
        double sum_wy = hsum2(swy);
        if (t < t_act) {
            double xw = xj[t] * w_cap[t];
            xqj[t] = xw;
            sum_w += xw;
            sum_wy += xw * y_vec[t];
        }
        rhs_b[j] = (1.0 - tau) * sum_w;
        rhs[j] = sum_wy;
    }

    gram_sym_4x4_neon(XQ, X_col, H, t_act, t_stride, p);
    if (!cholesky_factor(H, L, p)) return 0;
    cholesky_solve(L, rhs, beta, p);

    /* Initial pred = X * beta */
    gemv_x_beta_neon(X_col, beta, xb, t_act, t_stride, p);

    double abs_r_sum = 0.0, y_norm = 0.0;
    for (uint32_t t = 0; t < t_act; ++t) {
        double rt = y_vec[t] - xb[t];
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
    const float64x2_t vtiny = vdupq_n_f64(1e-300);
    const float64x2_t vcap = vdupq_n_f64(1e14);
    const float64x2_t vone = vdupq_n_f64(1.0);

    int converged = 0;
    for (int iter = 0; iter < 160; ++iter) {
        /* Step A: Fused single-pass pred = X * beta */
        gemv_x_beta_neon(X_col, beta, xb, t_act, t_stride, p);

        /* Step B: NEON residuals, gap, norm_d2, q_diag, xi */
        double gap = 0.0, norm_d2 = 0.0;
        {
            float64x2_t vgap = vdupq_n_f64(0.0);
            float64x2_t vnd2 = vdupq_n_f64(0.0);
            uint32_t t = 0;
            for (; t + 2 <= t_act; t += 2) {
                float64x2_t yv = vld1q_f64(y_vec + t);
                float64x2_t pv = vld1q_f64(xb + t);
                float64x2_t dv = vld1q_f64(d + t);
                float64x2_t sv = vld1q_f64(s + t);
                float64x2_t zv = vld1q_f64(z + t);
                float64x2_t wv = vld1q_f64(w + t);
                float64x2_t rdt = vaddq_f64(vsubq_f64(vsubq_f64(yv, pv), wv), zv);
                vst1q_f64(r_d + t, rdt);
                vnd2 = vfmaq_f64(vnd2, rdt, rdt);
                vgap = vfmaq_f64(vfmaq_f64(vgap, dv, zv), sv, wv);
                float64x2_t denom = vmaxnmq_f64(vfmaq_f64(vmulq_f64(sv, zv), dv, wv), vtiny);
                float64x2_t qv = vminnmq_f64(vdivq_f64(vmulq_f64(dv, sv), denom), vcap);
                vst1q_f64(q_diag + t, qv);
                vst1q_f64(xi + t, vsubq_f64(vaddq_f64(rdt, wv), zv));
            }
            gap = hsum2(vgap);
            norm_d2 = hsum2(vnd2);
            if (t < t_act) {
                double rdt = y_vec[t] - xb[t] - w[t] + z[t];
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
        }

        /* Step C: 4-column fused XQ = Q*X, r_p = rhs_b - X^T d, rhs = XQ^T xi - r_p */
        double norm_p2 = 0.0;
        uint32_t j = 0;
        for (; j + 4 <= p; j += 4) {
            const double *x0 = X_col + (size_t)(j + 0) * t_stride;
            const double *x1 = X_col + (size_t)(j + 1) * t_stride;
            const double *x2 = X_col + (size_t)(j + 2) * t_stride;
            const double *x3 = X_col + (size_t)(j + 3) * t_stride;
            double *xq0 = XQ + (size_t)(j + 0) * t_stride;
            double *xq1 = XQ + (size_t)(j + 1) * t_stride;
            double *xq2 = XQ + (size_t)(j + 2) * t_stride;
            double *xq3 = XQ + (size_t)(j + 3) * t_stride;
            float64x2_t xd0 = vdupq_n_f64(0.0), xd1 = vdupq_n_f64(0.0), xd2 = vdupq_n_f64(0.0), xd3 = vdupq_n_f64(0.0);
            float64x2_t rh0 = vdupq_n_f64(0.0), rh1 = vdupq_n_f64(0.0), rh2 = vdupq_n_f64(0.0), rh3 = vdupq_n_f64(0.0);
            uint32_t t = 0;
            for (; t + 2 <= t_act; t += 2) {
                float64x2_t vq = vld1q_f64(q_diag + t);
                float64x2_t vd = vld1q_f64(d + t);
                float64x2_t vxi = vld1q_f64(xi + t);
                float64x2_t vx0 = vld1q_f64(x0 + t);
                float64x2_t vx1 = vld1q_f64(x1 + t);
                float64x2_t vx2 = vld1q_f64(x2 + t);
                float64x2_t vx3 = vld1q_f64(x3 + t);
                float64x2_t qx0 = vmulq_f64(vq, vx0);
                float64x2_t qx1 = vmulq_f64(vq, vx1);
                float64x2_t qx2 = vmulq_f64(vq, vx2);
                float64x2_t qx3 = vmulq_f64(vq, vx3);
                vst1q_f64(xq0 + t, qx0);
                vst1q_f64(xq1 + t, qx1);
                vst1q_f64(xq2 + t, qx2);
                vst1q_f64(xq3 + t, qx3);
                xd0 = vfmaq_f64(xd0, vx0, vd);
                xd1 = vfmaq_f64(xd1, vx1, vd);
                xd2 = vfmaq_f64(xd2, vx2, vd);
                xd3 = vfmaq_f64(xd3, vx3, vd);
                rh0 = vfmaq_f64(rh0, qx0, vxi);
                rh1 = vfmaq_f64(rh1, qx1, vxi);
                rh2 = vfmaq_f64(rh2, qx2, vxi);
                rh3 = vfmaq_f64(rh3, qx3, vxi);
            }
            double tx[4] = {hsum2(xd0), hsum2(xd1), hsum2(xd2), hsum2(xd3)};
            double tr[4] = {hsum2(rh0), hsum2(rh1), hsum2(rh2), hsum2(rh3)};
            if (t < t_act) {
                double qt = q_diag[t], dt = d[t], xit = xi[t];
                double q0v = qt * x0[t]; xq0[t] = q0v; tx[0] += x0[t] * dt; tr[0] += q0v * xit;
                double q1v = qt * x1[t]; xq1[t] = q1v; tx[1] += x1[t] * dt; tr[1] += q1v * xit;
                double q2v = qt * x2[t]; xq2[t] = q2v; tx[2] += x2[t] * dt; tr[2] += q2v * xit;
                double q3v = qt * x3[t]; xq3[t] = q3v; tx[3] += x3[t] * dt; tr[3] += q3v * xit;
            }
            for (uint32_t c = 0; c < 4; ++c) {
                double rpj = rhs_b[j + c] - tx[c];
                r_p[j + c] = rpj;
                norm_p2 += rpj * rpj;
                rhs[j + c] = tr[c] - rpj;
            }
        }
        for (; j < p; ++j) {
            const double *xj = X_col + (size_t)j * t_stride;
            double *xqj = XQ + (size_t)j * t_stride;
            float64x2_t vxtd = vdupq_n_f64(0.0);
            float64x2_t vrhs = vdupq_n_f64(0.0);
            uint32_t t = 0;
            for (; t + 2 <= t_act; t += 2) {
                float64x2_t xv = vld1q_f64(xj + t);
                float64x2_t qx = vmulq_f64(vld1q_f64(q_diag + t), xv);
                vst1q_f64(xqj + t, qx);
                vxtd = vfmaq_f64(vxtd, xv, vld1q_f64(d + t));
                vrhs = vfmaq_f64(vrhs, qx, vld1q_f64(xi + t));
            }
            double xtd = hsum2(vxtd);
            double rhs_j = hsum2(vrhs);
            if (t < t_act) {
                double qx = q_diag[t] * xj[t];
                xqj[t] = qx;
                xtd += xj[t] * d[t];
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

        /* Step D: Register-blocked 4x4 weighted Gram H = XQ * X^T */
        gram_sym_4x4_neon(XQ, X_col, H, t_act, t_stride, p);
        if (!cholesky_factor(H, L, p)) return 0;
        cholesky_solve(L, rhs, db, p);

        /* Step E: Fused single-pass xdb = X * db */
        gemv_x_beta_neon(X_col, db, xb, t_act, t_stride, p);

        /* Branchless NEON FP64 predictor direction & ap_aff / ad_aff reduction */
        double ap_aff = 1.0, ad_aff = 1.0;
        {
            float64x2_t vap = vone;
            float64x2_t vad = vone;
            uint32_t t = 0;
            for (; t + 2 <= t_act; t += 2) {
                float64x2_t qv = vld1q_f64(q_diag + t);
                float64x2_t dd = vmulq_f64(qv, vsubq_f64(vld1q_f64(xi + t), vld1q_f64(xb + t)));
                vst1q_f64(dd_aff + t, dd);
                float64x2_t ds = vnegq_f64(dd);

                float64x2_t dv = vld1q_f64(d + t);
                float64x2_t sv = vld1q_f64(s + t);
                float64x2_t zv = vld1q_f64(z + t);
                float64x2_t wv = vld1q_f64(w + t);

                float64x2_t zd = vdivq_f64(zv, vmaxnmq_f64(dv, vtiny));
                float64x2_t ws = vdivq_f64(wv, vmaxnmq_f64(sv, vtiny));
                float64x2_t dz = vfmsq_f64(vnegq_f64(zv), zd, dd);
                float64x2_t dw = vfmaq_f64(vnegq_f64(wv), ws, dd);
                vst1q_f64(dz_aff + t, dz);
                vst1q_f64(dw_aff + t, dw);

                uint64x2_t m_dd = vcltzq_f64(dd);
                uint64x2_t m_ds = vcltzq_f64(ds);
                uint64x2_t m_dz = vcltzq_f64(dz);
                uint64x2_t m_dw = vcltzq_f64(dw);

                float64x2_t r_dd = vbslq_f64(m_dd, vdivq_f64(vnegq_f64(dv), dd), vone);
                float64x2_t r_ds = vbslq_f64(m_ds, vdivq_f64(vnegq_f64(sv), ds), vone);
                float64x2_t r_dz = vbslq_f64(m_dz, vdivq_f64(vnegq_f64(zv), dz), vone);
                float64x2_t r_dw = vbslq_f64(m_dw, vdivq_f64(vnegq_f64(wv), dw), vone);

                vap = vminnmq_f64(vap, vminnmq_f64(r_dd, r_ds));
                vad = vminnmq_f64(vad, vminnmq_f64(r_dz, r_dw));
            }
            ap_aff = hmin2(vap);
            ad_aff = hmin2(vad);
            if (t < t_act) {
                double dd = q_diag[t] * (xi[t] - xb[t]);
                double ds = -dd;
                double dt_v = d[t] > 1e-300 ? d[t] : 1e-300;
                double st_v = s[t] > 1e-300 ? s[t] : 1e-300;
                double dz = -z[t] - (z[t] / dt_v) * dd;
                double dw = -w[t] + (w[t] / st_v) * dd;
                dd_aff[t] = dd; dz_aff[t] = dz; dw_aff[t] = dw;
                if (dd < 0.0) { double r = -d[t] / dd; if (r < ap_aff) ap_aff = r; }
                if (ds < 0.0) { double r = -s[t] / ds; if (r < ap_aff) ap_aff = r; }
                if (dz < 0.0) { double r = -z[t] / dz; if (r < ad_aff) ad_aff = r; }
                if (dw < 0.0) { double r = -w[t] / dw; if (r < ad_aff) ad_aff = r; }
            }
        }

        double gap_aff = 0.0;
        {
            float64x2_t vap = vdupq_n_f64(ap_aff);
            float64x2_t vad = vdupq_n_f64(ad_aff);
            float64x2_t vga = vdupq_n_f64(0.0);
            uint32_t t = 0;
            for (; t + 2 <= t_act; t += 2) {
                float64x2_t ddv = vld1q_f64(dd_aff + t);
                float64x2_t da = vfmaq_f64(vld1q_f64(d + t), vap, ddv);
                float64x2_t sa = vfmsq_f64(vld1q_f64(s + t), vap, ddv);
                float64x2_t za = vfmaq_f64(vld1q_f64(z + t), vad, vld1q_f64(dz_aff + t));
                float64x2_t wa = vfmaq_f64(vld1q_f64(w + t), vad, vld1q_f64(dw_aff + t));
                vga = vfmaq_f64(vfmaq_f64(vga, da, za), sa, wa);
            }
            gap_aff = hsum2(vga);
            if (t < t_act) {
                gap_aff += (d[t] + ap_aff * dd_aff[t]) * (z[t] + ad_aff * dz_aff[t])
                         + (s[t] - ap_aff * dd_aff[t]) * (w[t] + ad_aff * dw_aff[t]);
            }
        }

        double mu = gap * inv_2n;
        double mu_aff = (gap_aff > 0.0 ? gap_aff : 0.0) * inv_2n;
        double ratio_mu = mu_aff / (mu > 1e-300 ? mu : 1e-300);
        double sigma = ratio_mu * ratio_mu * ratio_mu;
        if (sigma < 1e-5) sigma = 1e-5;
        if (sigma > 0.5) sigma = 0.5;
        double tau_mu = sigma * mu;

        /* Step F: Corrector RHS (reusing Cholesky factor L and XQ) */
        {
            float64x2_t vtm = vdupq_n_f64(tau_mu);
            uint32_t t = 0;
            for (; t + 2 <= t_act; t += 2) {
                float64x2_t dv = vld1q_f64(d + t);
                float64x2_t sv = vld1q_f64(s + t);
                float64x2_t zv = vld1q_f64(z + t);
                float64x2_t wv = vld1q_f64(w + t);
                float64x2_t ddv = vld1q_f64(dd_aff + t);
                float64x2_t dzv = vld1q_f64(dz_aff + t);
                float64x2_t dwv = vld1q_f64(dw_aff + t);
                float64x2_t cz = vdivq_f64(vfmsq_f64(vfmsq_f64(vtm, dv, zv), ddv, dzv), vmaxnmq_f64(dv, vtiny));
                float64x2_t cw = vdivq_f64(vfmaq_f64(vfmsq_f64(vtm, sv, wv), ddv, dwv), vmaxnmq_f64(sv, vtiny));
                vst1q_f64(dz_aff + t, cz);
                vst1q_f64(dw_aff + t, cw);
                vst1q_f64(xi + t, vaddq_f64(vsubq_f64(vld1q_f64(r_d + t), cw), cz));
            }
            if (t < t_act) {
                double dt_v = d[t] > 1e-300 ? d[t] : 1e-300;
                double st_v = s[t] > 1e-300 ? s[t] : 1e-300;
                double cz = (tau_mu - d[t] * z[t] - dd_aff[t] * dz_aff[t]) / dt_v;
                double cw = (tau_mu - s[t] * w[t] + dd_aff[t] * dw_aff[t]) / st_v;
                dz_aff[t] = cz;
                dw_aff[t] = cw;
                xi[t] = r_d[t] - cw + cz;
            }
        }

        /* 4-column fused rhs = XQ^T * xi - r_p */
        j = 0;
        for (; j + 4 <= p; j += 4) {
            const double *q0 = XQ + (size_t)(j + 0) * t_stride;
            const double *q1 = XQ + (size_t)(j + 1) * t_stride;
            const double *q2 = XQ + (size_t)(j + 2) * t_stride;
            const double *q3 = XQ + (size_t)(j + 3) * t_stride;
            float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0), a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
            uint32_t t = 0;
            for (; t + 2 <= t_act; t += 2) {
                float64x2_t vxi = vld1q_f64(xi + t);
                a0 = vfmaq_f64(a0, vld1q_f64(q0 + t), vxi);
                a1 = vfmaq_f64(a1, vld1q_f64(q1 + t), vxi);
                a2 = vfmaq_f64(a2, vld1q_f64(q2 + t), vxi);
                a3 = vfmaq_f64(a3, vld1q_f64(q3 + t), vxi);
            }
            double s0 = hsum2(a0), s1 = hsum2(a1), s2 = hsum2(a2), s3 = hsum2(a3);
            if (t < t_act) {
                double xit = xi[t];
                s0 += q0[t] * xit; s1 += q1[t] * xit; s2 += q2[t] * xit; s3 += q3[t] * xit;
            }
            rhs[j + 0] = s0 - r_p[j + 0];
            rhs[j + 1] = s1 - r_p[j + 1];
            rhs[j + 2] = s2 - r_p[j + 2];
            rhs[j + 3] = s3 - r_p[j + 3];
        }
        for (; j < p; ++j) {
            rhs[j] = dot_neon(XQ + (size_t)j * t_stride, xi, t_act) - r_p[j];
        }
        cholesky_solve(L, rhs, db, p);

        /* Fused single-pass xdb = X * db */
        gemv_x_beta_neon(X_col, db, xb, t_act, t_stride, p);

        /* Branchless NEON FP64 corrector step-length reduction */
        double ap = 1.0, ad = 1.0;
        {
            float64x2_t vap = vone;
            float64x2_t vad = vone;
            uint32_t t = 0;
            for (; t + 2 <= t_act; t += 2) {
                float64x2_t qv = vld1q_f64(q_diag + t);
                float64x2_t dd = vmulq_f64(qv, vsubq_f64(vld1q_f64(xi + t), vld1q_f64(xb + t)));
                vst1q_f64(dd_aff + t, dd);
                float64x2_t ds = vnegq_f64(dd);

                float64x2_t dv = vld1q_f64(d + t);
                float64x2_t sv = vld1q_f64(s + t);
                float64x2_t zv = vld1q_f64(z + t);
                float64x2_t wv = vld1q_f64(w + t);
                float64x2_t cz = vld1q_f64(dz_aff + t);
                float64x2_t cw = vld1q_f64(dw_aff + t);

                float64x2_t zd = vdivq_f64(zv, vmaxnmq_f64(dv, vtiny));
                float64x2_t ws = vdivq_f64(wv, vmaxnmq_f64(sv, vtiny));
                float64x2_t dz = vfmsq_f64(cz, zd, dd);
                float64x2_t dw = vfmaq_f64(cw, ws, dd);
                vst1q_f64(dz_aff + t, dz);
                vst1q_f64(dw_aff + t, dw);

                uint64x2_t m_dd = vcltzq_f64(dd);
                uint64x2_t m_ds = vcltzq_f64(ds);
                uint64x2_t m_dz = vcltzq_f64(dz);
                uint64x2_t m_dw = vcltzq_f64(dw);

                float64x2_t r_dd = vbslq_f64(m_dd, vdivq_f64(vnegq_f64(dv), dd), vone);
                float64x2_t r_ds = vbslq_f64(m_ds, vdivq_f64(vnegq_f64(sv), ds), vone);
                float64x2_t r_dz = vbslq_f64(m_dz, vdivq_f64(vnegq_f64(zv), dz), vone);
                float64x2_t r_dw = vbslq_f64(m_dw, vdivq_f64(vnegq_f64(wv), dw), vone);

                vap = vminnmq_f64(vap, vminnmq_f64(r_dd, r_ds));
                vad = vminnmq_f64(vad, vminnmq_f64(r_dz, r_dw));
            }
            ap = hmin2(vap);
            ad = hmin2(vad);
            if (t < t_act) {
                double dd = q_diag[t] * (xi[t] - xb[t]);
                double ds = -dd;
                double dt_v = d[t] > 1e-300 ? d[t] : 1e-300;
                double st_v = s[t] > 1e-300 ? s[t] : 1e-300;
                double dz = dz_aff[t] - (z[t] / dt_v) * dd;
                double dw = dw_aff[t] + (w[t] / st_v) * dd;
                dd_aff[t] = dd; dz_aff[t] = dz; dw_aff[t] = dw;
                if (dd < 0.0) { double r = -d[t] / dd; if (r < ap) ap = r; }
                if (ds < 0.0) { double r = -s[t] / ds; if (r < ap) ap = r; }
                if (dz < 0.0) { double r = -z[t] / dz; if (r < ad) ad = r; }
                if (dw < 0.0) { double r = -w[t] / dw; if (r < ad) ad = r; }
            }
        }

        double step_p = 0.99 * ap;
        if (step_p > 1.0) step_p = 1.0;
        double step_d = 0.99 * ad;
        if (step_d > 1.0) step_d = 1.0;

        {
            float64x2_t vsp = vdupq_n_f64(step_p);
            float64x2_t vsd = vdupq_n_f64(step_d);
            uint32_t t = 0;
            for (; t + 2 <= t_act; t += 2) {
                float64x2_t ddv = vld1q_f64(dd_aff + t);
                vst1q_f64(d + t, vfmaq_f64(vld1q_f64(d + t), vsp, ddv));
                vst1q_f64(s + t, vfmsq_f64(vld1q_f64(s + t), vsp, ddv));
                vst1q_f64(z + t, vfmaq_f64(vld1q_f64(z + t), vsd, vld1q_f64(dz_aff + t)));
                vst1q_f64(w + t, vfmaq_f64(vld1q_f64(w + t), vsd, vld1q_f64(dw_aff + t)));
            }
            if (t < t_act) {
                d[t] += step_p * dd_aff[t];
                s[t] -= step_p * dd_aff[t];
                z[t] += step_d * dz_aff[t];
                w[t] += step_d * dw_aff[t];
            }
        }
        for (uint32_t jj = 0; jj < p; ++jj) beta[jj] += step_d * db[jj];
    }

    if (!converged) return 0;
    for (uint32_t j = 0; j < p; ++j) beta_out[j] = beta[j];
    return 1;
}

/* 4x8 FP64 Register-Blocked Eisenberg-Noe Clearing Kernel (exact counterpart of Leisenberg_noe_4x8) */
static int run_eisenberg_noe_neon(
    const ParsedInput *restrict inp,
    double *restrict out_shortfall,
    double *restrict out_eq_loss,
    double *restrict out_tot_def,
    double *restrict out_cont_def,
    double *restrict out_rounds,
    double *restrict out_bank_freq,
    Scratch *restrict sc
) {
    const uint32_t N = inp->hdr.N;
    const uint32_t K = inp->hdr.K_topos;
    const uint32_t M = inp->hdr.M_scen;
    const double *restrict p_bar = inp->p_bar;
    const double *restrict e_base = inp->e_base;
    const double *restrict shocks = inp->shocks;

    double *p_cur = sc->p_cur;
    double *p_nxt = sc->p_nxt;
    double *restrict e_tile = sc->e_tile;
    double *restrict inflow_base = sc->inflow_base;
    const float64x2_t vzero = vdupq_n_f64(0.0);

    for (uint32_t k = 0; k < K; ++k) {
        const double *restrict pt = inp->Pi_T + (size_t)k * N * N;
        double *restrict sf_k = out_shortfall + (size_t)k * M;
        double *restrict el_k = out_eq_loss + (size_t)k * M;
        double *restrict td_k = out_tot_def + (size_t)k * M;
        double *restrict cd_k = out_cont_def + (size_t)k * M;
        double *restrict rd_k = out_rounds + (size_t)k * M;
        double *restrict bf_k = out_bank_freq + (size_t)k * N;

        for (uint32_t i = 0; i < N; ++i) {
            bf_k[i] = 0.0;
            inflow_base[i] = dot_neon(pt + (size_t)i * N, p_bar, N);
        }

        for (uint32_t m0 = 0; m0 < M; m0 += 8) {
            for (uint32_t i = 0; i < N; ++i) {
                double pb = p_bar[i];
                double eb = e_base[i];
                float64x2_t vpb = vdupq_n_f64(pb);
                vst1q_f64(p_cur + (size_t)i * 8 + 0, vpb);
                vst1q_f64(p_cur + (size_t)i * 8 + 2, vpb);
                vst1q_f64(p_cur + (size_t)i * 8 + 4, vpb);
                vst1q_f64(p_cur + (size_t)i * 8 + 6, vpb);
                for (uint32_t lane = 0; lane < 8; ++lane) {
                    e_tile[(size_t)i * 8 + lane] = eb - shocks[(size_t)(m0 + lane) * N + i];
                }
            }

            uint32_t active_mask = 0xFFU;
            uint32_t iters_lane[8] = {0, 0, 0, 0, 0, 0, 0, 0};

            for (uint32_t it = 1; it <= 500; ++it) {
                const double *restrict pc = p_cur;
                double *restrict pn = p_nxt;
                float64x2_t md0 = vzero, md1 = vzero, md2 = vzero, md3 = vzero;
                uint32_t i = 0;

                /* 4x8 Register-Blocked Main Pass (16 NEON accumulators, j+2 unrolled indexed FMA) */
                for (; i + 4 <= N; i += 4) {
                    const double *r0 = pt + (size_t)(i + 0) * N;
                    const double *r1 = pt + (size_t)(i + 1) * N;
                    const double *r2 = pt + (size_t)(i + 2) * N;
                    const double *r3 = pt + (size_t)(i + 3) * N;

                    float64x2_t a00 = vzero, a01 = vzero, a02 = vzero, a03 = vzero;
                    float64x2_t a10 = vzero, a11 = vzero, a12 = vzero, a13 = vzero;
                    float64x2_t a20 = vzero, a21 = vzero, a22 = vzero, a23 = vzero;
                    float64x2_t a30 = vzero, a31 = vzero, a32 = vzero, a33 = vzero;

                    uint32_t j = 0;
                    for (; j + 2 <= N; j += 2) {
                        float64x2_t w0 = vld1q_f64(r0 + j);
                        float64x2_t w1 = vld1q_f64(r1 + j);
                        float64x2_t w2 = vld1q_f64(r2 + j);
                        float64x2_t w3 = vld1q_f64(r3 + j);

                        const double *pj0 = pc + (size_t)j * 8;
                        float64x2_t p0 = vld1q_f64(pj0 + 0);
                        float64x2_t p1 = vld1q_f64(pj0 + 2);
                        float64x2_t p2 = vld1q_f64(pj0 + 4);
                        float64x2_t p3 = vld1q_f64(pj0 + 6);

                        a00 = vfmaq_laneq_f64(a00, p0, w0, 0); a01 = vfmaq_laneq_f64(a01, p1, w0, 0);
                        a02 = vfmaq_laneq_f64(a02, p2, w0, 0); a03 = vfmaq_laneq_f64(a03, p3, w0, 0);
                        a10 = vfmaq_laneq_f64(a10, p0, w1, 0); a11 = vfmaq_laneq_f64(a11, p1, w1, 0);
                        a12 = vfmaq_laneq_f64(a12, p2, w1, 0); a13 = vfmaq_laneq_f64(a13, p3, w1, 0);
                        a20 = vfmaq_laneq_f64(a20, p0, w2, 0); a21 = vfmaq_laneq_f64(a21, p1, w2, 0);
                        a22 = vfmaq_laneq_f64(a22, p2, w2, 0); a23 = vfmaq_laneq_f64(a23, p3, w2, 0);
                        a30 = vfmaq_laneq_f64(a30, p0, w3, 0); a31 = vfmaq_laneq_f64(a31, p1, w3, 0);
                        a32 = vfmaq_laneq_f64(a32, p2, w3, 0); a33 = vfmaq_laneq_f64(a33, p3, w3, 0);

                        const double *pj1 = pj0 + 8;
                        p0 = vld1q_f64(pj1 + 0);
                        p1 = vld1q_f64(pj1 + 2);
                        p2 = vld1q_f64(pj1 + 4);
                        p3 = vld1q_f64(pj1 + 6);

                        a00 = vfmaq_laneq_f64(a00, p0, w0, 1); a01 = vfmaq_laneq_f64(a01, p1, w0, 1);
                        a02 = vfmaq_laneq_f64(a02, p2, w0, 1); a03 = vfmaq_laneq_f64(a03, p3, w0, 1);
                        a10 = vfmaq_laneq_f64(a10, p0, w1, 1); a11 = vfmaq_laneq_f64(a11, p1, w1, 1);
                        a12 = vfmaq_laneq_f64(a12, p2, w1, 1); a13 = vfmaq_laneq_f64(a13, p3, w1, 1);
                        a20 = vfmaq_laneq_f64(a20, p0, w2, 1); a21 = vfmaq_laneq_f64(a21, p1, w2, 1);
                        a22 = vfmaq_laneq_f64(a22, p2, w2, 1); a23 = vfmaq_laneq_f64(a23, p3, w2, 1);
                        a30 = vfmaq_laneq_f64(a30, p0, w3, 1); a31 = vfmaq_laneq_f64(a31, p1, w3, 1);
                        a32 = vfmaq_laneq_f64(a32, p2, w3, 1); a33 = vfmaq_laneq_f64(a33, p3, w3, 1);
                    }
                    if (j < N) {
                        const double *pj = pc + (size_t)j * 8;
                        float64x2_t p0 = vld1q_f64(pj + 0), p1 = vld1q_f64(pj + 2);
                        float64x2_t p2 = vld1q_f64(pj + 4), p3 = vld1q_f64(pj + 6);
                        float64x2_t w0 = vdupq_n_f64(r0[j]), w1 = vdupq_n_f64(r1[j]);
                        float64x2_t w2 = vdupq_n_f64(r2[j]), w3 = vdupq_n_f64(r3[j]);
                        a00 = vfmaq_f64(a00, p0, w0); a01 = vfmaq_f64(a01, p1, w0);
                        a02 = vfmaq_f64(a02, p2, w0); a03 = vfmaq_f64(a03, p3, w0);
                        a10 = vfmaq_f64(a10, p0, w1); a11 = vfmaq_f64(a11, p1, w1);
                        a12 = vfmaq_f64(a12, p2, w1); a13 = vfmaq_f64(a13, p3, w1);
                        a20 = vfmaq_f64(a20, p0, w2); a21 = vfmaq_f64(a21, p1, w2);
                        a22 = vfmaq_f64(a22, p2, w2); a23 = vfmaq_f64(a23, p3, w2);
                        a30 = vfmaq_f64(a30, p0, w3); a31 = vfmaq_f64(a31, p1, w3);
                        a32 = vfmaq_f64(a32, p2, w3); a33 = vfmaq_f64(a33, p3, w3);
                    }

                    /* Clamp and accumulate max_diff for all 4 rows */
                    #define EN_CLAMP_ROW(R_OFF, V0, V1, V2, V3) do { \
                        float64x2_t _vpb = vdupq_n_f64(p_bar[i + (R_OFF)]); \
                        const double *_ei = e_tile + (size_t)(i + (R_OFF)) * 8; \
                        const double *_pi = pc     + (size_t)(i + (R_OFF)) * 8; \
                        double *_po       = pn     + (size_t)(i + (R_OFF)) * 8; \
                        float64x2_t _n0 = vminnmq_f64(_vpb, vmaxnmq_f64(vzero, vaddq_f64((V0), vld1q_f64(_ei + 0)))); \
                        float64x2_t _n1 = vminnmq_f64(_vpb, vmaxnmq_f64(vzero, vaddq_f64((V1), vld1q_f64(_ei + 2)))); \
                        float64x2_t _n2 = vminnmq_f64(_vpb, vmaxnmq_f64(vzero, vaddq_f64((V2), vld1q_f64(_ei + 4)))); \
                        float64x2_t _n3 = vminnmq_f64(_vpb, vmaxnmq_f64(vzero, vaddq_f64((V3), vld1q_f64(_ei + 6)))); \
                        md0 = vmaxnmq_f64(md0, vabsq_f64(vsubq_f64(_n0, vld1q_f64(_pi + 0)))); \
                        md1 = vmaxnmq_f64(md1, vabsq_f64(vsubq_f64(_n1, vld1q_f64(_pi + 2)))); \
                        md2 = vmaxnmq_f64(md2, vabsq_f64(vsubq_f64(_n2, vld1q_f64(_pi + 4)))); \
                        md3 = vmaxnmq_f64(md3, vabsq_f64(vsubq_f64(_n3, vld1q_f64(_pi + 6)))); \
                        vst1q_f64(_po + 0, _n0); vst1q_f64(_po + 2, _n1); \
                        vst1q_f64(_po + 4, _n2); vst1q_f64(_po + 6, _n3); \
                    } while (0)

                    EN_CLAMP_ROW(0, a00, a01, a02, a03);
                    EN_CLAMP_ROW(1, a10, a11, a12, a13);
                    EN_CLAMP_ROW(2, a20, a21, a22, a23);
                    EN_CLAMP_ROW(3, a30, a31, a32, a33);
                    #undef EN_CLAMP_ROW
                }

                /* Tail rows (N % 4): 1x8 NEON */
                for (; i < N; ++i) {
                    const double *row = pt + (size_t)i * N;
                    float64x2_t a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero;
                    for (uint32_t j = 0; j < N; ++j) {
                        float64x2_t pij = vdupq_n_f64(row[j]);
                        const double *pj = pc + (size_t)j * 8;
                        a0 = vfmaq_f64(a0, pij, vld1q_f64(pj + 0));
                        a1 = vfmaq_f64(a1, pij, vld1q_f64(pj + 2));
                        a2 = vfmaq_f64(a2, pij, vld1q_f64(pj + 4));
                        a3 = vfmaq_f64(a3, pij, vld1q_f64(pj + 6));
                    }
                    float64x2_t vpb = vdupq_n_f64(p_bar[i]);
                    const double *ei = e_tile + (size_t)i * 8;
                    const double *pi = pc + (size_t)i * 8;
                    double *po = pn + (size_t)i * 8;

                    float64x2_t n0 = vminnmq_f64(vpb, vmaxnmq_f64(vzero, vaddq_f64(a0, vld1q_f64(ei + 0))));
                    float64x2_t n1 = vminnmq_f64(vpb, vmaxnmq_f64(vzero, vaddq_f64(a1, vld1q_f64(ei + 2))));
                    float64x2_t n2 = vminnmq_f64(vpb, vmaxnmq_f64(vzero, vaddq_f64(a2, vld1q_f64(ei + 4))));
                    float64x2_t n3 = vminnmq_f64(vpb, vmaxnmq_f64(vzero, vaddq_f64(a3, vld1q_f64(ei + 6))));

                    md0 = vmaxnmq_f64(md0, vabsq_f64(vsubq_f64(n0, vld1q_f64(pi + 0))));
                    md1 = vmaxnmq_f64(md1, vabsq_f64(vsubq_f64(n1, vld1q_f64(pi + 2))));
                    md2 = vmaxnmq_f64(md2, vabsq_f64(vsubq_f64(n2, vld1q_f64(pi + 4))));
                    md3 = vmaxnmq_f64(md3, vabsq_f64(vsubq_f64(n3, vld1q_f64(pi + 6))));

                    vst1q_f64(po + 0, n0);
                    vst1q_f64(po + 2, n1);
                    vst1q_f64(po + 4, n2);
                    vst1q_f64(po + 6, n3);
                }

                double *tmp = p_cur; p_cur = p_nxt; p_nxt = tmp;

                double md[8];
                vst1q_f64(md + 0, md0);
                vst1q_f64(md + 2, md1);
                vst1q_f64(md + 4, md2);
                vst1q_f64(md + 6, md3);
                uint32_t next_mask = 0;
                for (uint32_t lane = 0; lane < 8; ++lane) {
                    if (active_mask & (1U << lane)) {
                        iters_lane[lane] = it;
                        if (md[lane] > 1e-12) next_mask |= (1U << lane);
                    }
                }
                active_mask = next_mask;
                if (active_mask == 0) break;
            }
            if (active_mask != 0) return 0;

            double sf[8] = {0}, el[8] = {0}, td[8] = {0}, fd[8] = {0};
            for (uint32_t i = 0; i < N; ++i) {
                const double *row = pt + (size_t)i * N;
                float64x2_t a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero;
                for (uint32_t j = 0; j < N; ++j) {
                    float64x2_t pij = vdupq_n_f64(row[j]);
                    const double *pj = p_cur + (size_t)j * 8;
                    a0 = vfmaq_f64(a0, pij, vld1q_f64(pj + 0));
                    a1 = vfmaq_f64(a1, pij, vld1q_f64(pj + 2));
                    a2 = vfmaq_f64(a2, pij, vld1q_f64(pj + 4));
                    a3 = vfmaq_f64(a3, pij, vld1q_f64(pj + 6));
                }
                double acc[8];
                vst1q_f64(acc + 0, a0);
                vst1q_f64(acc + 2, a1);
                vst1q_f64(acc + 4, a2);
                vst1q_f64(acc + 6, a3);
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
        ok &= qr_frisch_newton_neon(sc.X_col, xi_sec, sc.w_act, T, T_stride, P, h->tau1, bv1, &sc);
        ok &= qr_frisch_newton_neon(sc.X_col, xi_sec, sc.w_act, T, T_stride, P, h->tau2, bv2, &sc);
        ok &= qr_frisch_newton_neon(sc.X_col, xi_sec, sc.w_act, T, T_stride, P, 0.50,    bv5, &sc);

        double *col_xi = sc.X_col + (size_t)P * T_stride;
        for (uint32_t t = 0; t < T; ++t) col_xi[t] = xi_sec[t];
        ok &= qr_frisch_newton_neon(sc.X_col, inp.X_sys, sc.w_act, T, T_stride, P + 1U, h->tau1, bc1, &sc);
        ok &= qr_frisch_newton_neon(sc.X_col, inp.X_sys, sc.w_act, T, T_stride, P + 1U, h->tau2, bc2, &sc);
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
            ok &= qr_frisch_newton_neon(sc.X_col, col_xi, sc.w_act, t_act, T_stride, P, h->tau1, bv1, &sc);
            ok &= qr_frisch_newton_neon(sc.X_col, col_xi, sc.w_act, t_act, T_stride, P, 0.50,    bv5, &sc);
            ok &= qr_frisch_newton_neon(sc.X_col, sc.y_act, sc.w_act, t_act, T_stride, P + 1U, h->tau1, bc1, &sc);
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
    if (!run_eisenberg_noe_neon(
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
