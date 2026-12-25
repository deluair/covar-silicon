#ifndef COVAR_COMMON_H
#define COVAR_COMMON_H

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define COVAR_IN_MAGIC  "COVR0001"
#define COVAR_OUT_MAGIC "COVO0001"
#define COVAR_VERSION   1U

/* Exact deterministic exit codes shared across covar_arm64, covar_c, covar_c_simd */
#define EXIT_OK               0
#define EXIT_ARGS             2
#define EXIT_OPEN_IN          3
#define EXIT_FSTAT_IN         4
#define EXIT_MMAP             5
#define EXIT_READ             6
#define EXIT_HEADER           7
#define EXIT_DIMS             8
#define EXIT_DOMAIN           9
#define EXIT_INPUT_NONFINITE  10
#define EXIT_OPEN_OUT         11
#define EXIT_FSTAT_OUT        12
#define EXIT_ALIAS            13
#define EXIT_OUTPUT_NONFINITE 14
#define EXIT_FTRUNCATE        15
#define EXIT_WRITE            16
#define EXIT_CLOSE            17

#define MAX_INPUT_BYTES (256ULL * 1024ULL * 1024ULL)

typedef struct __attribute__((packed)) {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t T;
    uint32_t P;
    uint32_t S;
    uint32_t B;
    uint32_t N;
    uint32_t K_topos;
    uint32_t M_scen;
    uint32_t block_len;
    double   tau1;
    double   tau2;
    double   srisk_k;
    double   srisk_d;
} CovarInHeader;

typedef struct __attribute__((packed)) {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t S;
    uint32_t P;
    uint32_t B;
    uint32_t N;
    uint32_t K_topos;
    uint32_t M_scen;
    uint64_t compute_ticks;
    uint64_t cntfrq_hz;
    uint64_t qr_ticks;
    uint64_t en_ticks;
    uint64_t reserved;
} CovarOutHeader;

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL);
}

static inline int check_all_finite(const double *arr, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!is_finite_f64(arr[i])) {
            return 0;
        }
    }
    return 1;
}

/* Subnormal-safe IEEE-754 double exp(x) matching ARM64 kernel implementation */
static inline double covar_exp_safe(double x) {
    if (!is_finite_f64(x)) return x;
    if (x > 709.782712893384) return HUGE_VAL;
    if (x < -745.1332191019412) return 0.0;
    const double inv_ln2 = 1.44269504088896340736;
    const double ln2_hi  = 6.93147180369123816490e-01;
    const double ln2_lo  = 1.90821492927058770002e-10;
    double kf = floor(x * inv_ln2 + 0.5);
    int64_t k = (int64_t)kf;
    double r = (x - kf * ln2_hi) - kf * ln2_lo;
    /* Degree-11 minimax/Taylor polynomial for exp(r) on |r| <= ln(2)/2 (accuracy < 1e-15) */
    double p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0
             + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0
             + r * (1.0 / 40320.0 + r * (1.0 / 362880.0 + r * (1.0 / 3628800.0
             + r * (1.0 / 39916800.0)))))))))));
    /* Subnormal-safe 2^k scaling: split if k <= -1022 so intermediate stays normal */
    if (k < -1022) {
        int64_t k1 = -1022;
        int64_t k2 = k - k1;
        uint64_t s1_bits = (uint64_t)(k1 + 1023) << 52; /* 2^-1022 = 2.225e-308 */
        uint64_t s2_bits = (uint64_t)(k2 + 1023) << 52;
        double s1, s2;
        memcpy(&s1, &s1_bits, 8);
        memcpy(&s2, &s2_bits, 8);
        return (p * s2) * s1;
    } else if (k > 1023) {
        int64_t k1 = 1023;
        int64_t k2 = k - k1;
        uint64_t s1_bits = (uint64_t)(k1 + 1023) << 52;
        uint64_t s2_bits = (uint64_t)(k2 + 1023) << 52;
        double s1, s2;
        memcpy(&s1, &s1_bits, 8);
        memcpy(&s2, &s2_bits, 8);
        return (p * s2) * s1;
    }
    uint64_t s_bits = (uint64_t)(k + 1023) << 52;
    double scale;
    memcpy(&scale, &s_bits, 8);
    return p * scale;
}

/* Subnormal-safe IEEE-754 double log(x) for x > 0 matching ARM64 kernel */
static inline double covar_log_safe(double x) {
    if (!is_finite_f64(x) || x <= 0.0) return NAN;
    uint64_t bits;
    memcpy(&bits, &x, 8);
    int64_t exp_adj = 0;
    /* Subnormal normalization: multiply by 2^54 so exponent becomes normal */
    if ((bits & 0x7FF0000000000000ULL) == 0) {
        x *= 18014398509481984.0; /* 2^54 */
        exp_adj = -54;
        memcpy(&bits, &x, 8);
    }
    int64_t e = (int64_t)((bits >> 52) & 0x7FFULL) - 1023 + exp_adj;
    uint64_t m_bits = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double m;
    memcpy(&m, &m_bits, 8);
    /* Reduce m to [sqrt(0.5), sqrt(2)] so |t| = |(m-1)/(m+1)| <= 0.1716 */
    if (m > 1.4142135623730951) {
        m *= 0.5;
        e += 1;
    }
    double t = (m - 1.0) / (m + 1.0);
    double t2 = t * t;
    /* log(m) = 2*t * (1 + t^2/3 + t^4/5 + ... + t^14/15) -> error < 1e-16 */
    double poly = 1.0 + t2 * (1.0 / 3.0 + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0
                + t2 * (1.0 / 9.0 + t2 * (1.0 / 11.0 + t2 * (1.0 / 13.0
                + t2 * (1.0 / 15.0)))))));
    const double ln2_hi = 6.93147180369123816490e-01;
    const double ln2_lo = 1.90821492927058770002e-10;
    double ef = (double)e;
    return (2.0 * t * poly + ef * ln2_lo) + ef * ln2_hi;
}

static inline int read_full_loop(int fd, uint8_t *buf, size_t nbytes) {
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = read(fd, buf + done, nbytes - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static inline int write_full_loop(int fd, const uint8_t *buf, size_t nbytes) {
    size_t done = 0;
    while (done < nbytes) {
        ssize_t w = write(fd, buf + done, nbytes - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

/* Hardened input/output setup: private anonymous input copy, deferred output open + TOCTOU-free aliasing guard */
typedef struct {
    int       in_fd;
    int       out_fd;
    dev_t     st_in_dev;
    ino_t     st_in_ino;
    uint8_t  *in_buf;
    size_t    in_size;
    size_t    in_map_size;
} HardenedIO;

static inline int hardened_read_input(const char *in_path, HardenedIO *io) {
    memset(io, 0, sizeof(*io));
    io->in_fd = -1;
    io->out_fd = -1;

    io->in_fd = open(in_path, O_RDONLY);
    if (io->in_fd < 0) return EXIT_OPEN_IN;

    struct stat st_in;
    if (fstat(io->in_fd, &st_in) != 0) {
        close(io->in_fd);
        io->in_fd = -1;
        return EXIT_FSTAT_IN;
    }
    if (!S_ISREG(st_in.st_mode) || st_in.st_size < (off_t)sizeof(CovarInHeader) ||
        (uint64_t)st_in.st_size > MAX_INPUT_BYTES) {
        close(io->in_fd);
        io->in_fd = -1;
        return EXIT_FSTAT_IN;
    }

    io->st_in_dev = st_in.st_dev;
    io->st_in_ino = st_in.st_ino;
    io->in_size = (size_t)st_in.st_size;
    size_t pg = 16384;
    io->in_map_size = (io->in_size + pg - 1) & ~(pg - 1);
    void *p = mmap(NULL, io->in_map_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) {
        close(io->in_fd);
        io->in_fd = -1;
        return EXIT_MMAP;
    }
    io->in_buf = (uint8_t *)p;

    if (read_full_loop(io->in_fd, io->in_buf, io->in_size) != 0) {
        munmap(io->in_buf, io->in_map_size);
        io->in_buf = NULL;
        close(io->in_fd);
        io->in_fd = -1;
        return EXIT_READ;
    }
    /* Close input fd after private copy is complete and verify close() return code */
    if (close(io->in_fd) != 0) {
        io->in_fd = -1;
        munmap(io->in_buf, io->in_map_size);
        io->in_buf = NULL;
        return EXIT_CLOSE;
    }
    io->in_fd = -1;
    return EXIT_OK;
}

/* Defer opening output until AFTER input header/dims/domain/finiteness validation
 * so invalid inputs never create or leave an empty output file. */
static inline int hardened_open_output(const char *out_path, HardenedIO *io) {
    /* Open output WITHOUT O_TRUNC so we can fstat and check (st_dev, st_ino) first! */
    io->out_fd = open(out_path, O_WRONLY | O_CREAT, 0644);
    if (io->out_fd < 0) {
        return EXIT_OPEN_OUT;
    }

    struct stat st_out;
    if (fstat(io->out_fd, &st_out) != 0) {
        close(io->out_fd);
        io->out_fd = -1;
        return EXIT_FSTAT_OUT;
    }

    if (io->st_in_dev == st_out.st_dev && io->st_in_ino == st_out.st_ino) {
        close(io->out_fd);
        io->out_fd = -1;
        return EXIT_ALIAS;
    }
    return EXIT_OK;
}

static inline int hardened_write_and_close(HardenedIO *io, const uint8_t *out_buf, size_t out_size) {
    if (ftruncate(io->out_fd, 0) != 0) {
        close(io->out_fd);
        return EXIT_FTRUNCATE;
    }
    if (write_full_loop(io->out_fd, out_buf, out_size) != 0) {
        close(io->out_fd);
        return EXIT_WRITE;
    }
    if (close(io->out_fd) != 0) {
        io->out_fd = -1;
        return EXIT_CLOSE;
    }
    io->out_fd = -1;
    return EXIT_OK;
}

/* Cholesky solve for small SPD matrix A (p x p, p <= 12).
 * Attempt 0 tries pure unregularized Cholesky (reg = 0) so well-conditioned active-set
 * normal equations are never perturbed; retries add adaptive diagonal regularization. */
static inline int cholesky_factor(const double *restrict H, double *restrict L, uint32_t p) {
    double diag_max = 1.0;
    for (uint32_t i = 0; i < p; ++i) {
        double d = H[i * p + i];
        if (d > diag_max) diag_max = d;
    }
    double reg = 0.0;
    for (int attempt = 0; attempt < 8; ++attempt) {
        int ok = 1;
        for (uint32_t i = 0; i < p * p; ++i) L[i] = 0.0;
        for (uint32_t i = 0; i < p; ++i) {
            for (uint32_t j = 0; j <= i; ++j) {
                double sum = H[i * p + j];
                if (i == j) sum += reg;
                for (uint32_t k = 0; k < j; ++k) {
                    sum -= L[i * p + k] * L[j * p + k];
                }
                if (i == j) {
                    if (sum <= 0.0 || !is_finite_f64(sum)) {
                        ok = 0;
                        break;
                    }
                    L[i * p + i] = sqrt(sum);
                } else {
                    L[i * p + j] = sum / L[j * p + j];
                }
            }
            if (!ok) break;
        }
        if (ok) return 1;
        reg = (attempt == 0) ? (1e-15 * diag_max) : (reg * 100.0);
    }
    return 0;
}

static inline void cholesky_solve(const double *restrict L, const double *restrict rhs, double *restrict sol, uint32_t p) {
    double tmp[16];
    for (uint32_t i = 0; i < p; ++i) {
        double s = rhs[i];
        for (uint32_t k = 0; k < i; ++k) s -= L[i * p + k] * tmp[k];
        tmp[i] = s / L[i * p + i];
    }
    for (int i = (int)p - 1; i >= 0; --i) {
        double s = tmp[i];
        for (uint32_t k = (uint32_t)i + 1; k < p; ++k) s -= L[k * p + (uint32_t)i] * sol[k];
        sol[i] = s / L[(uint32_t)i * p + (uint32_t)i];
    }
}

/* Validate parsed input payload and compute exact expected offsets */
typedef struct {
    CovarInHeader  hdr;
    uint32_t       n_blocks;
    const double  *M_mat;
    const double  *X_sec;
    const double  *X_sys;
    const uint32_t *boot_starts;
    const double  *bank_debt;
    const double  *bank_equity;
    const double  *bank_beta;
    const double  *p_bar;
    const double  *e_base;
    const double  *Pi_T;
    const double  *shocks;
    /* Math probe pointers when flags == 1 */
    const double  *probe_a;
    const double  *probe_b;
} ParsedInput;

static inline int parse_and_validate_input(const uint8_t *buf, size_t size, ParsedInput *out) {
    memset(out, 0, sizeof(*out));
    if (size < sizeof(CovarInHeader)) return EXIT_HEADER;
    memcpy(&out->hdr, buf, sizeof(CovarInHeader));
    const CovarInHeader *h = &out->hdr;

    if (memcmp(h->magic, COVAR_IN_MAGIC, 8) != 0 || h->version != COVAR_VERSION) {
        return EXIT_HEADER;
    }
    if (h->flags != 0U && h->flags != 1U) {
        return EXIT_HEADER;
    }

    if (h->flags == 1U) {
        /* Subnormal math probe mode: payload = 2 * N doubles (probe_a[N], probe_b[N]) */
        if (h->N == 0U || h->N > 65536U) return EXIT_DIMS;
        uint64_t expected = (uint64_t)sizeof(CovarInHeader) + 2ULL * (uint64_t)h->N * 8ULL;
        if (expected != (uint64_t)size) return EXIT_DIMS;
        out->probe_a = (const double *)(buf + sizeof(CovarInHeader));
        out->probe_b = out->probe_a + h->N;
        if (!check_all_finite(out->probe_a, h->N) || !check_all_finite(out->probe_b, h->N)) {
            return EXIT_INPUT_NONFINITE;
        }
        for (uint32_t i = 0; i < h->N; ++i) {
            if (out->probe_b[i] <= 0.0) return EXIT_DOMAIN;
        }
        return EXIT_OK;
    }

    /* Normal full compute mode validation */
    if (h->T < 32U || h->T > 100000U ||
        h->P < 2U || h->P > 11U ||
        h->S < 1U || h->S > 16U ||
        h->B > 10000U ||
        h->N < 2U || h->N > 256U ||
        h->K_topos < 1U || h->K_topos > 8U ||
        h->M_scen < 8U || h->M_scen > 100000U || (h->M_scen % 8U) != 0U ||
        h->block_len < 1U || h->block_len > h->T) {
        return EXIT_DIMS;
    }

    if (!is_finite_f64(h->tau1) || !is_finite_f64(h->tau2) ||
        !is_finite_f64(h->srisk_k) || !is_finite_f64(h->srisk_d)) {
        return EXIT_INPUT_NONFINITE;
    }
    if (h->tau1 <= 0.0 || h->tau1 >= 1.0 || h->tau2 <= 0.0 || h->tau2 >= 1.0 ||
        h->srisk_k <= 0.0 || h->srisk_k >= 1.0 || h->srisk_d <= 0.0 || h->srisk_d >= 1.0) {
        return EXIT_DOMAIN;
    }

    uint64_t T = h->T, P = h->P, S = h->S, B = h->B, N = h->N, K = h->K_topos, M = h->M_scen;
    uint32_t n_blocks = (h->T + h->block_len - 1U) / h->block_len;
    out->n_blocks = n_blocks;

    uint64_t off = sizeof(CovarInHeader);
    uint64_t sz_M = T * P * 8ULL;
    uint64_t sz_Xsec = S * T * 8ULL;
    uint64_t sz_Xsys = T * 8ULL;
    uint64_t sz_boot = B * (uint64_t)n_blocks * 4ULL;
    uint64_t pad_boot = (8ULL - (sz_boot % 8ULL)) % 8ULL;
    uint64_t sz_bank_vecs = 5ULL * N * 8ULL; /* debt, equity, beta, p_bar, e_base */
    uint64_t sz_Pi = K * N * N * 8ULL;
    uint64_t sz_shocks = M * N * 8ULL;

    uint64_t total = off + sz_M + sz_Xsec + sz_Xsys + sz_boot + pad_boot + sz_bank_vecs + sz_Pi + sz_shocks;
    if (total != (uint64_t)size) {
        return EXIT_DIMS;
    }

    out->M_mat = (const double *)(buf + off); off += sz_M;
    out->X_sec = (const double *)(buf + off); off += sz_Xsec;
    out->X_sys = (const double *)(buf + off); off += sz_Xsys;
    out->boot_starts = (const uint32_t *)(buf + off); off += sz_boot + pad_boot;
    out->bank_debt = (const double *)(buf + off); off += N * 8ULL;
    out->bank_equity = (const double *)(buf + off); off += N * 8ULL;
    out->bank_beta = (const double *)(buf + off); off += N * 8ULL;
    out->p_bar = (const double *)(buf + off); off += N * 8ULL;
    out->e_base = (const double *)(buf + off); off += N * 8ULL;
    out->Pi_T = (const double *)(buf + off); off += sz_Pi;
    out->shocks = (const double *)(buf + off); off += sz_shocks;

    /* Input finiteness checks (IEEE-754 0x7FF) */
    if (!check_all_finite(out->M_mat, (size_t)(T * P)) ||
        !check_all_finite(out->X_sec, (size_t)(S * T)) ||
        !check_all_finite(out->X_sys, (size_t)T) ||
        !check_all_finite(out->bank_debt, (size_t)(5ULL * N)) ||
        !check_all_finite(out->Pi_T, (size_t)(K * N * N)) ||
        !check_all_finite(out->shocks, (size_t)(M * N))) {
        return EXIT_INPUT_NONFINITE;
    }

    /* Domain checks */
    for (uint64_t i = 0; i < B * (uint64_t)n_blocks; ++i) {
        if (out->boot_starts[i] >= h->T) return EXIT_DOMAIN;
    }
    for (uint32_t i = 0; i < h->N; ++i) {
        if (out->bank_debt[i] < 0.0 || out->bank_equity[i] <= 0.0 ||
            out->bank_beta[i] < 0.0 || out->p_bar[i] < 0.0) {
            return EXIT_DOMAIN;
        }
    }
    /* Pi_T[k][i][j] = Pi[k][j][i] >= 0 and column sums of Pi_T (= row sums of Pi) <= 1 + 1e-6 */
    for (uint32_t k = 0; k < h->K_topos; ++k) {
        const double *pt = out->Pi_T + (size_t)k * h->N * h->N;
        for (uint32_t j = 0; j < h->N; ++j) {
            double col_sum = 0.0;
            for (uint32_t i = 0; i < h->N; ++i) {
                double v = pt[(size_t)i * h->N + j];
                if (v < 0.0) return EXIT_DOMAIN;
                col_sum += v;
            }
            if (col_sum > 1.0 + 1e-6) return EXIT_DOMAIN;
        }
    }
    return EXIT_OK;
}

static inline size_t compute_output_payload_doubles(const CovarInHeader *h) {
    if (h->flags == 1U) {
        return 2ULL * (size_t)h->N;
    }
    size_t T = h->T, P = h->P, S = h->S, B = h->B, N = h->N, K = h->K_topos, M = h->M_scen;
    size_t n_coef = S * (3 * P + 2 * (P + 1));
    size_t n_series = S * 4 * T;
    size_t n_boot = S * 2 * B;
    size_t n_srisk = 2 * N;
    size_t n_en = K * (5 * M + N);
    return n_coef + n_series + n_boot + n_srisk + n_en;
}

#endif /* COVAR_COMMON_H */
