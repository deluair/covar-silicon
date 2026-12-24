/*
 * covar_arm64.s — Raw Apple Silicon ARM64+NEON Systemic Risk Kernel
 *
 * Implements (ZERO libc, ZERO libm, ZERO dylibs, direct Darwin SVC #0x80):
 *   1. Hardened I/O: TOCTOU-free aliasing guard (open O_WRONLY|O_CREAT without O_TRUNC,
 *      fstat64 dev/ino compare, private MAP_PRIVATE|MAP_ANON read copy, ftruncate only after
 *      validation & compute, checked write & close, IEEE-754 0x7FF input & output finiteness).
 *   2. Subnormal-safe IEEE-754 double exp(x) and log(x) + flags==1 direct math probe.
 *   3. Adrian-Brunnermeier (2016) Quantile Regression CoVaR & DeltaCoVaR (Frisch-Newton
 *      Mehrotra Predictor-Corrector IPM) + Circular Block Bootstrap (B=1,000):
 *        - Register-blocked 4x4 NEON FP64 SYRK/GEMM Gram builder (16 accs v16..v31, zero spill)
 *        - Fused single-pass NEON FP64 X*beta GEMV (indexed fmla.2d, zero intermediate stores)
 *        - 4-column fused XQ / r_p / rhs streaming pass
 *        - Branchless NEON FP64 step-length reductions (fcmlt / bsl / fminnm)
 *   4. Acharya-Engle-Richardson SRISK Capital Shortfall (k=8%, LRMES = 1 - exp(beta*log(1-d))).
 *   5. Eisenberg-Noe (2001) Interbank Clearing Fixed-Point (3 RAS topologies x 10,000 shocks):
 *        - 4x8 FP64 register-blocked microkernel (4 rows x 8 scenarios in v16..v31,
 *          unrolled j+2 with indexed fmla.2d d[0]/d[1], zero dup, zero spill).
 *
 * Strict ARM64 ABI / Darwin hygiene:
 *   - NEVER touches x18 (Darwin reserved platform register).
 *   - ZERO data embedded in __TEXT,__text (all constants in __TEXT,__const).
 *   - ZERO udf or undefined opcodes in disassembly.
 */

.equ SYS_EXIT,      1
.equ SYS_READ,      3
.equ SYS_WRITE,     4
.equ SYS_OPEN,      5
.equ SYS_CLOSE,     6
.equ SYS_MUNMAP,    73
.equ SYS_MMAP,      197
.equ SYS_FTRUNCATE, 201
.equ SYS_FSTAT64,   339

.equ O_RDONLY,          0x0000
.equ O_WRONLY_CREAT,    0x0201   /* O_WRONLY(1) | O_CREAT(0x200), NO O_TRUNC */
.equ PROT_RW,           0x0003
.equ MAP_PRIVATE_ANON,  0x1002

/* struct stat64 offsets on arm64-apple-darwin */
.equ STAT_ST_DEV,   0     /* int32 */
.equ STAT_ST_MODE,  4     /* uint16 */
.equ STAT_ST_INO,   8     /* uint64 */
.equ STAT_ST_SIZE,  96    /* int64 */
.equ S_IFMT,        0xF000
.equ S_IFREG,       0x8000

/* Exact deterministic exit codes */
.equ EXIT_OK,               0
.equ EXIT_ARGS,             2
.equ EXIT_OPEN_IN,          3
.equ EXIT_FSTAT_IN,         4
.equ EXIT_MMAP,             5
.equ EXIT_READ,             6
.equ EXIT_HEADER,           7
.equ EXIT_DIMS,             8
.equ EXIT_DOMAIN,           9
.equ EXIT_INPUT_NONFINITE,  10
.equ EXIT_OPEN_OUT,         11
.equ EXIT_FSTAT_OUT,        12
.equ EXIT_ALIAS,            13
.equ EXIT_OUTPUT_NONFINITE, 14
.equ EXIT_FTRUNCATE,        15
.equ EXIT_WRITE,            16
.equ EXIT_CLOSE,            17

/* Constant pool offsets off x27 (__TEXT,__const) */
.equ C_ZERO,     0
.equ C_ONE,      16
.equ C_HALF,     32
.equ C_099,      48
.equ C_1E_300,   64
.equ C_1E14,     80
.equ C_1E_14,    96
.equ C_1E_13,    112
.equ C_1E_11,    128
.equ C_1E_5,     144
.equ C_100,      160
.equ C_1E_12,    176
.equ C_1E_9,     192
.equ C_1E_6,     208
.equ C_TWO,      224
.equ C_INV_LN2,  240
.equ C_LN2_HI,   256
.equ C_LN2_LO,   272
.equ C_EXP_HI,   288
.equ C_EXP_LO,   304
.equ C_2P54,     320
.equ C_SQRT2,    336
.equ C_EXP_POLY, 352   /* 10 doubles: 1/2! .. 1/11! */
.equ C_LOG_POLY, 432   /* 7 doubles: 1/3, 1/5, .. 1/15 */
.equ C_IN_MAGIC, 496
.equ C_OUT_MAGIC,504
.equ C_INF_MASK, 512
.equ C_QNAN,     520

/* Input Header offsets (80 bytes) */
.equ IH_MAGIC,     0
.equ IH_VERSION,   8
.equ IH_FLAGS,     12
.equ IH_T,         16
.equ IH_P,         20
.equ IH_S,         24
.equ IH_B,         28
.equ IH_N,         32
.equ IH_K_TOPOS,   36
.equ IH_M_SCEN,    40
.equ IH_BLOCK_LEN, 44
.equ IH_TAU1,      48
.equ IH_TAU2,      56
.equ IH_SRISK_K,   64
.equ IH_SRISK_D,   72
.equ IH_SIZE,      80

/* Output Header offsets (80 bytes) */
.equ OH_MAGIC,      0
.equ OH_VERSION,    8
.equ OH_FLAGS,      12
.equ OH_S,          16
.equ OH_P,          20
.equ OH_B,          24
.equ OH_N,          28
.equ OH_K_TOPOS,    32
.equ OH_M_SCEN,     36
.equ OH_TICKS,      40
.equ OH_CNTFRQ,     48
.equ OH_QR_TICKS,   56
.equ OH_EN_TICKS,   64
.equ OH_RESERVED,   72
.equ OH_SIZE,       80

/* Context struct stored on main stack (pointed to by x28) */
.equ CTX_IN_FD,        0
.equ CTX_OUT_FD,       8
.equ CTX_IN_BUF,       16
.equ CTX_IN_SIZE,      24
.equ CTX_IN_MAP,       32
.equ CTX_OUT_BUF,      40
.equ CTX_OUT_BYTES,    48
.equ CTX_OUT_MAP,      56
.equ CTX_OUT_NF64,     64
.equ CTX_SCR_BUF,      72
.equ CTX_SCR_MAP,      80
.equ CTX_T,            88
.equ CTX_P,            96
.equ CTX_S,            104
.equ CTX_B,            112
.equ CTX_N,            120
.equ CTX_K,            128
.equ CTX_M,            136
.equ CTX_BLKLEN,       144
.equ CTX_NBLOCKS,      152
.equ CTX_T_STRIDE,     160
/* Input payload pointers */
.equ CTX_M_MAT,        168
.equ CTX_X_SEC,        176
.equ CTX_X_SYS,        184
.equ CTX_BOOT_ST,      192
.equ CTX_DEBT,         200
.equ CTX_EQUITY,       208
.equ CTX_BETA,         216
.equ CTX_P_BAR,        224
.equ CTX_E_BASE,       232
.equ CTX_PI_T,         240
.equ CTX_SHOCKS,       248
/* Scratch pointers */
.equ CTX_X_COL,        256
.equ CTX_XQ_COL,       264
.equ CTX_Y_ACT,        272
.equ CTX_W_ACT,        280
.equ CTX_D,            288
.equ CTX_S_VEC,        296
.equ CTX_Z,            304
.equ CTX_W_VEC,        312
.equ CTX_R_D,          320
.equ CTX_Q_DIAG,       328
.equ CTX_XI,           336
.equ CTX_DD_AFF,       344
.equ CTX_DZ_AFF,       352
.equ CTX_DW_AFF,       360
.equ CTX_XB,           368
.equ CTX_W_FULL,       376
.equ CTX_P_CUR,        384
.equ CTX_P_NXT,        392
.equ CTX_E_TILE,       400
.equ CTX_INFLOW_B,     408
/* Output payload pointers */
.equ CTX_O_BV1,        416
.equ CTX_O_BV2,        424
.equ CTX_O_BV5,        432
.equ CTX_O_BC1,        440
.equ CTX_O_BC2,        448
.equ CTX_O_VQ1,        456
.equ CTX_O_VQ2,        464
.equ CTX_O_DC1,        472
.equ CTX_O_DC2,        480
.equ CTX_O_BOOT_DC,    488
.equ CTX_O_BOOT_BS,    496
.equ CTX_O_LRMES,      504
.equ CTX_O_SRISK,      512
.equ CTX_O_EN_SF,      520
.equ CTX_O_EN_EL,      528
.equ CTX_O_EN_TD,      536
.equ CTX_O_EN_CD,      544
.equ CTX_O_EN_RD,      552
.equ CTX_O_EN_BF,      560
/* Doubles from header */
.equ CTX_TAU1,         568
.equ CTX_TAU2,         576
.equ CTX_SRISK_K,      584
.equ CTX_SRISK_D,      592
.equ CTX_FLAGS,        600
/* mean_m[12] = 96 bytes at 608..704 */
.equ CTX_MEAN_M,       608
/* stat buffers: st_in at 704 (144 B), st_out at 848 (144 B) -> 992 -> align 1024 */
.equ CTX_ST_IN,        704
.equ CTX_ST_OUT,       848
.equ CTX_SIZE,         1024

/* ============================================================================
 * __TEXT,__text — 100% pure instructions, zero embedded data
 * ============================================================================ */
.section __TEXT,__text,regular,pure_instructions
.p2align 2
.globl _main
_main:
    /* First instruction is patched by build_arm64.py to point x27 -> __TEXT,__const */
    .globl _patch_const_adr
_patch_const_adr:
    adr     x27, _patch_const_adr

    /* Check argc == 3 (x0 = argc, x1 = argv) */
    cmp     x0, #3
    b.eq    Largs_ok
    mov     x0, #EXIT_ARGS
    b       Lsys_exit

Largs_ok:
    /* Allocate CTX_SIZE (1024 B) on stack, keep x28 = ctx */
    sub     sp, sp, #CTX_SIZE
    mov     x28, sp
    mov     x19, x1          /* x19 = argv */

    /* Initialize fds = -1 */
    mov     x2, #-1
    str     x2, [x28, #CTX_IN_FD]
    str     x2, [x28, #CTX_OUT_FD]

    /* 1. open(argv[1], O_RDONLY, 0) */
    ldr     x0, [x19, #8]
    mov     x1, #O_RDONLY
    mov     x2, #0
    mov     x16, #SYS_OPEN
    svc     #0x80
    b.cs    Lerr_open_in
    str     x0, [x28, #CTX_IN_FD]
    mov     x20, x0          /* x20 = in_fd */

    /* 2. fstat64(in_fd, &st_in) */
    mov     x0, x20
    add     x1, x28, #CTX_ST_IN
    mov     x16, #SYS_FSTAT64
    svc     #0x80
    b.cs    Lerr_fstat_in

    /* Verify S_ISREG(st_mode) and IH_SIZE <= st_size <= 256 MiB */
    add     x2, x28, #CTX_ST_IN
    ldrh    w3, [x2, #STAT_ST_MODE]
    and     w3, w3, #S_IFMT
    cmp     w3, #S_IFREG
    b.ne    Lerr_fstat_in
    ldr     x4, [x2, #STAT_ST_SIZE]
    cmp     x4, #IH_SIZE
    b.lt    Lerr_fstat_in
    mov     x5, #1
    lsl     x5, x5, #28      /* 256 MiB */
    cmp     x4, x5
    b.gt    Lerr_fstat_in
    str     x4, [x28, #CTX_IN_SIZE]

    /* 3. mmap private anonymous buffer for input copy (defer opening output until AFTER input validation!) */
    ldr     x4, [x28, #CTX_IN_SIZE]
    mov     x6, #16383
    add     x5, x4, x6
    and     x5, x5, #~16383
    str     x5, [x28, #CTX_IN_MAP]

    mov     x0, #0
    mov     x1, x5
    mov     x2, #PROT_RW
    mov     x3, #MAP_PRIVATE_ANON
    mov     x4, #-1
    mov     x5, #0
    mov     x16, #SYS_MMAP
    svc     #0x80
    b.cs    Lerr_mmap
    str     x0, [x28, #CTX_IN_BUF]
    mov     x22, x0          /* x22 = in_buf */

    /* 4. read() loop into private anonymous buffer */
    ldr     x23, [x28, #CTX_IN_SIZE]   /* remaining bytes */
    mov     x24, x22                   /* cur ptr */
Lread_loop:
    cbz     x23, Lread_done
    mov     x0, x20
    mov     x1, x24
    mov     x2, x23
    mov     x16, #SYS_READ
    svc     #0x80
    b.cs    Lread_err_chk
    cbz     x0, Lerr_read
    add     x24, x24, x0
    sub     x23, x23, x0
    b       Lread_loop
Lread_err_chk:
    cmp     x0, #4           /* EINTR */
    b.eq    Lread_loop
    b       Lerr_read

Lread_done:
    /* 5. Close input fd and strictly check SYS_CLOSE return code */
    mov     x0, x20
    mov     x16, #SYS_CLOSE
    svc     #0x80
    b.cs    Lerr_close
    mov     x2, #-1
    str     x2, [x28, #CTX_IN_FD]

    /* 8. Validate Header Magic, Version, Flags */
    ldr     x0, [x22, #IH_MAGIC]
    ldr     x1, [x27, #C_IN_MAGIC]
    cmp     x0, x1
    b.ne    Lerr_header
    ldr     w0, [x22, #IH_VERSION]
    cmp     w0, #1
    b.ne    Lerr_header
    ldr     w0, [x22, #IH_FLAGS]
    cmp     w0, #1
    b.hi    Lerr_header
    str     x0, [x28, #CTX_FLAGS]

    /* Branch to flags==1 subnormal math probe mode if flags == 1 */
    cmp     w0, #1
    b.eq    Lmath_probe_mode

    /* 9. Validate Normal Mode Dims */
    ldr     w0, [x22, #IH_T]
    cmp     w0, #32
    b.lo    Lerr_dims
    mov     w1, #100000 & 0xFFFF
    movk    w1, #100000 >> 16, lsl #16
    cmp     w0, w1
    b.hi    Lerr_dims
    str     x0, [x28, #CTX_T]

    ldr     w0, [x22, #IH_P]
    cmp     w0, #2
    b.lo    Lerr_dims
    cmp     w0, #11
    b.hi    Lerr_dims
    str     x0, [x28, #CTX_P]

    ldr     w0, [x22, #IH_S]
    cmp     w0, #1
    b.lo    Lerr_dims
    cmp     w0, #16
    b.hi    Lerr_dims
    str     x0, [x28, #CTX_S]

    ldr     w0, [x22, #IH_B]
    mov     w1, #10000
    cmp     w0, w1
    b.hi    Lerr_dims
    str     x0, [x28, #CTX_B]

    ldr     w0, [x22, #IH_N]
    cmp     w0, #2
    b.lo    Lerr_dims
    cmp     w0, #256
    b.hi    Lerr_dims
    str     x0, [x28, #CTX_N]

    ldr     w0, [x22, #IH_K_TOPOS]
    cmp     w0, #1
    b.lo    Lerr_dims
    cmp     w0, #8
    b.hi    Lerr_dims
    str     x0, [x28, #CTX_K]

    ldr     w0, [x22, #IH_M_SCEN]
    cmp     w0, #8
    b.lo    Lerr_dims
    mov     w1, #100000 & 0xFFFF
    movk    w1, #100000 >> 16, lsl #16
    cmp     w0, w1
    b.hi    Lerr_dims
    tst     w0, #7
    b.ne    Lerr_dims
    str     x0, [x28, #CTX_M]

    ldr     w0, [x22, #IH_BLOCK_LEN]
    cbz     w0, Lerr_dims
    ldr     x1, [x28, #CTX_T]
    cmp     x0, x1
    b.hi    Lerr_dims
    str     x0, [x28, #CTX_BLKLEN]

    /* n_blocks = (T + block_len - 1) / block_len */
    add     x2, x1, x0
    sub     x2, x2, #1
    udiv    x2, x2, x0
    str     x2, [x28, #CTX_NBLOCKS]

    /* T_stride = (T + 3) & ~3 */
    add     x2, x1, #3
    and     x2, x2, #~3
    str     x2, [x28, #CTX_T_STRIDE]

    /* Check finiteness of 4 header doubles (tau1, tau2, srisk_k, srisk_d) */
    add     x0, x22, #IH_TAU1
    mov     x1, #4
    bl      Lcheck_finite
    cbz     x0, Lerr_in_nonfin

    /* Check domain: 0 < tau1, tau2, srisk_k, srisk_d < 1 */
    ldr     d10, [x27, #C_ZERO]
    ldr     d11, [x27, #C_ONE]
    ldr     d0, [x22, #IH_TAU1]
    str     d0, [x28, #CTX_TAU1]
    fcmp    d0, d10
    b.le    Lerr_domain
    fcmp    d0, d11
    b.ge    Lerr_domain

    ldr     d0, [x22, #IH_TAU2]
    str     d0, [x28, #CTX_TAU2]
    fcmp    d0, d10
    b.le    Lerr_domain
    fcmp    d0, d11
    b.ge    Lerr_domain

    ldr     d0, [x22, #IH_SRISK_K]
    str     d0, [x28, #CTX_SRISK_K]
    fcmp    d0, d10
    b.le    Lerr_domain
    fcmp    d0, d11
    b.ge    Lerr_domain

    ldr     d0, [x22, #IH_SRISK_D]
    str     d0, [x28, #CTX_SRISK_D]
    fcmp    d0, d10
    b.le    Lerr_domain
    fcmp    d0, d11
    b.ge    Lerr_domain

    /* Compute exact input byte offsets and verify total == CTX_IN_SIZE */
    ldr     x1, [x28, #CTX_T]
    ldr     x2, [x28, #CTX_P]
    ldr     x3, [x28, #CTX_S]
    ldr     x4, [x28, #CTX_B]
    ldr     x5, [x28, #CTX_N]
    ldr     x6, [x28, #CTX_K]
    ldr     x7, [x28, #CTX_M]
    ldr     x8, [x28, #CTX_NBLOCKS]

    add     x9, x22, #IH_SIZE
    str     x9, [x28, #CTX_M_MAT]
    mul     x10, x1, x2
    add     x9, x9, x10, lsl #3

    str     x9, [x28, #CTX_X_SEC]
    mul     x10, x3, x1
    add     x9, x9, x10, lsl #3

    str     x9, [x28, #CTX_X_SYS]
    add     x9, x9, x1, lsl #3

    str     x9, [x28, #CTX_BOOT_ST]
    mul     x10, x4, x8
    lsl     x10, x10, #2          /* bytes = B * n_blocks * 4 */
    add     x10, x10, #7
    and     x10, x10, #~7         /* 8-byte aligned */
    add     x9, x9, x10

    str     x9, [x28, #CTX_DEBT]
    add     x9, x9, x5, lsl #3
    str     x9, [x28, #CTX_EQUITY]
    add     x9, x9, x5, lsl #3
    str     x9, [x28, #CTX_BETA]
    add     x9, x9, x5, lsl #3
    str     x9, [x28, #CTX_P_BAR]
    add     x9, x9, x5, lsl #3
    str     x9, [x28, #CTX_E_BASE]
    add     x9, x9, x5, lsl #3

    str     x9, [x28, #CTX_PI_T]
    mul     x10, x5, x5
    mul     x10, x10, x6
    add     x9, x9, x10, lsl #3

    str     x9, [x28, #CTX_SHOCKS]
    mul     x10, x7, x5
    add     x9, x9, x10, lsl #3

    sub     x10, x9, x22
    ldr     x11, [x28, #CTX_IN_SIZE]
    cmp     x10, x11
    b.ne    Lerr_dims

    /* Check finiteness on all input double arrays */
    /* Block 1: M_mat + X_sec + X_sys = (T*P + S*T + T) doubles contiguous from CTX_M_MAT */
    ldr     x0, [x28, #CTX_M_MAT]
    ldr     x1, [x28, #CTX_T]
    ldr     x2, [x28, #CTX_P]
    ldr     x3, [x28, #CTX_S]
    add     x2, x2, x3
    add     x2, x2, #1
    mul     x1, x1, x2
    bl      Lcheck_finite
    cbz     x0, Lerr_in_nonfin

    /* Block 2: debt..shocks contiguous from CTX_DEBT: 5*N + K*N*N + M*N */
    ldr     x0, [x28, #CTX_DEBT]
    ldr     x5, [x28, #CTX_N]
    ldr     x6, [x28, #CTX_K]
    ldr     x7, [x28, #CTX_M]
    mul     x1, x6, x5
    add     x1, x1, x7
    add     x1, x1, #5
    mul     x1, x1, x5
    bl      Lcheck_finite
    cbz     x0, Lerr_in_nonfin

    /* Domain check: boot_starts < T */
    ldr     x0, [x28, #CTX_BOOT_ST]
    ldr     x1, [x28, #CTX_B]
    ldr     x2, [x28, #CTX_NBLOCKS]
    mul     x1, x1, x2
    ldr     x3, [x28, #CTX_T]
Lchk_boot:
    cbz     x1, Lchk_boot_ok
    ldr     w4, [x0], #4
    cmp     x4, x3
    b.hs    Lerr_domain
    sub     x1, x1, #1
    b       Lchk_boot
Lchk_boot_ok:

    /* Domain check: debt >= 0, equity > 0, beta >= 0, p_bar >= 0 */
    ldr     x5, [x28, #CTX_N]
    ldr     x0, [x28, #CTX_DEBT]
    ldr     x1, [x28, #CTX_EQUITY]
    ldr     x2, [x28, #CTX_BETA]
    ldr     x3, [x28, #CTX_P_BAR]
    ldr     d10, [x27, #C_ZERO]
Lchk_bank:
    cbz     x5, Lchk_bank_ok
    ldr     d0, [x0], #8
    fcmp    d0, d10
    b.lt    Lerr_domain
    ldr     d0, [x1], #8
    fcmp    d0, d10
    b.le    Lerr_domain
    ldr     d0, [x2], #8
    fcmp    d0, d10
    b.lt    Lerr_domain
    ldr     d0, [x3], #8
    fcmp    d0, d10
    b.lt    Lerr_domain
    sub     x5, x5, #1
    b       Lchk_bank
Lchk_bank_ok:

    /* Domain check: Pi_T >= 0 and column sums <= 1 + 1e-6 */
    ldr     x6, [x28, #CTX_K]
    ldr     x5, [x28, #CTX_N]
    ldr     x0, [x28, #CTX_PI_T]
    ldr     d10, [x27, #C_ZERO]
    ldr     d11, [x27, #C_ONE]
    ldr     d12, [x27, #C_1E_6]
    fadd    d11, d11, d12    /* 1.0 + 1e-6 */
    mov     x7, #0           /* k */
Lchk_pi_k:
    cmp     x7, x6
    b.hs    Lchk_pi_ok
    mul     x8, x5, x5
    mul     x8, x8, x7
    add     x9, x0, x8, lsl #3  /* pt = Pi_T + k*N*N */
    mov     x10, #0          /* j (column) */
Lchk_pi_j:
    cmp     x10, x5
    b.hs    Lchk_pi_k_next
    fmov    d1, xzr          /* col_sum = 0 */
    mov     x11, #0          /* i (row) */
    add     x12, x9, x10, lsl #3
Lchk_pi_i:
    cmp     x11, x5
    b.hs    Lchk_pi_j_done
    ldr     d0, [x12]
    fcmp    d0, d10
    b.lt    Lerr_domain
    fadd    d1, d1, d0
    add     x12, x12, x5, lsl #3
    add     x11, x11, #1
    b       Lchk_pi_i
Lchk_pi_j_done:
    fcmp    d1, d11
    b.gt    Lerr_domain
    add     x10, x10, #1
    b       Lchk_pi_j
Lchk_pi_k_next:
    add     x7, x7, #1
    b       Lchk_pi_k
Lchk_pi_ok:
    /* 10. Open output ONLY after full input validation & enforce TOCTOU-free (st_dev, st_ino) guard */
    bl      Lopen_and_check_out

    /* 11. Allocate & pre-touch output buffer */
    ldr     x1, [x28, #CTX_T]
    ldr     x2, [x28, #CTX_P]
    ldr     x3, [x28, #CTX_S]
    ldr     x4, [x28, #CTX_B]
    ldr     x5, [x28, #CTX_N]
    ldr     x6, [x28, #CTX_K]
    ldr     x7, [x28, #CTX_M]

    /* n_out_f64 = S*(5*P + 2 + 4*T + 2*B) + 2*N + K*(5*M + N) */
    mov     x8, #5
    mul     x9, x2, x8
    add     x9, x9, #2
    add     x9, x9, x1, lsl #2
    add     x9, x9, x4, lsl #1
    mul     x9, x9, x3
    add     x9, x9, x5, lsl #1
    mul     x10, x7, x8
    add     x10, x10, x5
    mul     x10, x10, x6
    add     x9, x9, x10
    str     x9, [x28, #CTX_OUT_NF64]

    lsl     x10, x9, #3
    add     x10, x10, #OH_SIZE
    str     x10, [x28, #CTX_OUT_BYTES]
    mov     x12, #16383
    add     x11, x10, x12
    and     x11, x11, #~16383
    str     x11, [x28, #CTX_OUT_MAP]

    mov     x0, #0
    mov     x1, x11
    mov     x2, #PROT_RW
    mov     x3, #MAP_PRIVATE_ANON
    mov     x4, #-1
    mov     x5, #0
    mov     x16, #SYS_MMAP
    svc     #0x80
    b.cs    Lerr_mmap
    str     x0, [x28, #CTX_OUT_BUF]

    /* Pre-touch output buffer every 4096 B */
    ldr     x1, [x28, #CTX_OUT_BYTES]
    mov     x2, #0
Ltouch_out:
    cmp     x2, x1
    b.hs    Ltouch_out_done
    strb    wzr, [x0, x2]
    add     x2, x2, #4096
    b       Ltouch_out
Ltouch_out_done:

    /* Fill output header */
    ldr     x3, [x27, #C_OUT_MAGIC]
    str     x3, [x0, #OH_MAGIC]
    mov     w3, #1
    str     w3, [x0, #OH_VERSION]
    str     wzr, [x0, #OH_FLAGS]
    ldr     x3, [x28, #CTX_S]
    str     w3, [x0, #OH_S]
    ldr     x3, [x28, #CTX_P]
    str     w3, [x0, #OH_P]
    ldr     x3, [x28, #CTX_B]
    str     w3, [x0, #OH_B]
    ldr     x3, [x28, #CTX_N]
    str     w3, [x0, #OH_N]
    ldr     x3, [x28, #CTX_K]
    str     w3, [x0, #OH_K_TOPOS]
    ldr     x3, [x28, #CTX_M]
    str     w3, [x0, #OH_M_SCEN]
    mrs     x3, cntfrq_el0
    str     x3, [x0, #OH_CNTFRQ]
    str     xzr, [x0, #OH_RESERVED]

    /* Partition output pointers */
    add     x9, x0, #OH_SIZE
    ldr     x1, [x28, #CTX_T]
    ldr     x2, [x28, #CTX_P]
    ldr     x3, [x28, #CTX_S]
    ldr     x4, [x28, #CTX_B]
    ldr     x5, [x28, #CTX_N]
    ldr     x6, [x28, #CTX_K]
    ldr     x7, [x28, #CTX_M]

    mul     x10, x3, x2       /* S*P */
    str     x9, [x28, #CTX_O_BV1]
    add     x9, x9, x10, lsl #3
    str     x9, [x28, #CTX_O_BV2]
    add     x9, x9, x10, lsl #3
    str     x9, [x28, #CTX_O_BV5]
    add     x9, x9, x10, lsl #3

    add     x11, x2, #1
    mul     x10, x3, x11      /* S*(P+1) */
    str     x9, [x28, #CTX_O_BC1]
    add     x9, x9, x10, lsl #3
    str     x9, [x28, #CTX_O_BC2]
    add     x9, x9, x10, lsl #3

    mul     x10, x3, x1       /* S*T */
    str     x9, [x28, #CTX_O_VQ1]
    add     x9, x9, x10, lsl #3
    str     x9, [x28, #CTX_O_VQ2]
    add     x9, x9, x10, lsl #3
    str     x9, [x28, #CTX_O_DC1]
    add     x9, x9, x10, lsl #3
    str     x9, [x28, #CTX_O_DC2]
    add     x9, x9, x10, lsl #3

    mul     x10, x3, x4       /* S*B */
    str     x9, [x28, #CTX_O_BOOT_DC]
    add     x9, x9, x10, lsl #3
    str     x9, [x28, #CTX_O_BOOT_BS]
    add     x9, x9, x10, lsl #3

    str     x9, [x28, #CTX_O_LRMES]
    add     x9, x9, x5, lsl #3
    str     x9, [x28, #CTX_O_SRISK]
    add     x9, x9, x5, lsl #3

    mul     x10, x6, x7       /* K*M */
    str     x9, [x28, #CTX_O_EN_SF]
    add     x9, x9, x10, lsl #3
    str     x9, [x28, #CTX_O_EN_EL]
    add     x9, x9, x10, lsl #3
    str     x9, [x28, #CTX_O_EN_TD]
    add     x9, x9, x10, lsl #3
    str     x9, [x28, #CTX_O_EN_CD]
    add     x9, x9, x10, lsl #3
    str     x9, [x28, #CTX_O_EN_RD]
    add     x9, x9, x10, lsl #3
    str     x9, [x28, #CTX_O_EN_BF]

    /* 11. Allocate & pre-touch private scratch workspace BEFORE timed compute */
    ldr     x1, [x28, #CTX_T_STRIDE]
    ldr     x2, [x28, #CTX_P]
    add     x2, x2, #1         /* P_max = P+1 */
    ldr     x5, [x28, #CTX_N]
    /* scratch_f64 = (2*P_max + 14)*T_stride + 25*N */
    lsl     x8, x2, #1
    add     x8, x8, #14
    mul     x8, x8, x1
    mov     x9, #25
    madd    x8, x5, x9, x8
    lsl     x8, x8, #3
    mov     x12, #16383
    add     x11, x8, x12
    and     x11, x11, #~16383
    str     x11, [x28, #CTX_SCR_MAP]

    mov     x0, #0
    mov     x1, x11
    mov     x2, #PROT_RW
    mov     x3, #MAP_PRIVATE_ANON
    mov     x4, #-1
    mov     x5, #0
    mov     x16, #SYS_MMAP
    svc     #0x80
    b.cs    Lerr_mmap
    str     x0, [x28, #CTX_SCR_BUF]

    /* Pre-touch scratch */
    mov     x2, #0
Ltouch_scr:
    cmp     x2, x8
    b.hs    Ltouch_scr_done
    strb    wzr, [x0, x2]
    add     x2, x2, #4096
    b       Ltouch_scr
Ltouch_scr_done:

    /* Partition scratch pointers */
    ldr     x1, [x28, #CTX_T_STRIDE]
    ldr     x2, [x28, #CTX_P]
    add     x2, x2, #1
    mul     x3, x2, x1         /* P_max * T_stride */
    lsl     x3, x3, #3
    lsl     x4, x1, #3         /* T_stride * 8 */
    ldr     x5, [x28, #CTX_N]
    lsl     x6, x5, #6         /* N * 8 * 8 */

    mov     x9, x0
    str     x9, [x28, #CTX_X_COL]
    add x9, x9, x3
    str     x9, [x28, #CTX_XQ_COL]
    add x9, x9, x3
    str     x9, [x28, #CTX_Y_ACT]
    add x9, x9, x4
    str     x9, [x28, #CTX_W_ACT]
    add x9, x9, x4
    str     x9, [x28, #CTX_D]
    add x9, x9, x4
    str     x9, [x28, #CTX_S_VEC]
    add x9, x9, x4
    str     x9, [x28, #CTX_Z]
    add x9, x9, x4
    str     x9, [x28, #CTX_W_VEC]
    add x9, x9, x4
    str     x9, [x28, #CTX_R_D]
    add x9, x9, x4
    str     x9, [x28, #CTX_Q_DIAG]
    add x9, x9, x4
    str     x9, [x28, #CTX_XI]
    add x9, x9, x4
    str     x9, [x28, #CTX_DD_AFF]
    add x9, x9, x4
    str     x9, [x28, #CTX_DZ_AFF]
    add x9, x9, x4
    str     x9, [x28, #CTX_DW_AFF]
    add x9, x9, x4
    str     x9, [x28, #CTX_XB]
    add x9, x9, x4
    str     x9, [x28, #CTX_W_FULL]
    add x9, x9, x4
    str     x9, [x28, #CTX_P_CUR]
    add x9, x9, x6
    str     x9, [x28, #CTX_P_NXT]
    add x9, x9, x6
    str     x9, [x28, #CTX_E_TILE]
    add x9, x9, x6
    str     x9, [x28, #CTX_INFLOW_B]

    /* ========================================================================
     * === TIMED COMPUTE REGION START (Exact CNTVCT_EL0) ===
     * ======================================================================== */
    isb
    mrs     x19, cntvct_el0      /* x19 = t_start */

    /* Stage 1: Populate full-sample w_act = 1.0 and X_col[0..P-1] = transpose(M_mat) */
    ldr     x1, [x28, #CTX_T]
    ldr     x2, [x28, #CTX_P]
    ldr     x3, [x28, #CTX_T_STRIDE]
    ldr     x4, [x28, #CTX_W_ACT]
    ldr     d0, [x27, #C_ONE]
    mov     x5, #0
Linit_w1:
    cmp     x5, x1
    b.hs    Linit_w1_done
    str     d0, [x4, x5, lsl #3]
    add     x5, x5, #1
    b       Linit_w1
Linit_w1_done:

    ldr     x4, [x28, #CTX_M_MAT]
    ldr     x5, [x28, #CTX_X_COL]
    mov     x6, #0               /* j = 0..P-1 */
Ltrans_j:
    cmp     x6, x2
    b.hs    Ltrans_done
    mul     x7, x6, x3
    add     x7, x5, x7, lsl #3   /* dst col j */
    add     x8, x4, x6, lsl #3   /* src M_mat[0][j] */
    lsl     x9, x2, #3           /* row stride = P * 8 */
    mov     x10, #0
Ltrans_t:
    cmp     x10, x1
    b.hs    Ltrans_j_next
    ldr     d0, [x8]
    str     d0, [x7, x10, lsl #3]
    add     x8, x8, x9
    add     x10, x10, #1
    b       Ltrans_t
Ltrans_j_next:
    add     x6, x6, #1
    b       Ltrans_j
Ltrans_done:

    /* Loop s_i = 0..S-1 for full-sample VaR / CoVaR / DeltaCoVaR */
    mov     x20, #0              /* x20 = s_i */
Ls1_sec_loop:
    ldr     x0, [x28, #CTX_S]
    cmp     x20, x0
    b.hs    Ls1_done

    ldr     x21, [x28, #CTX_T]
    ldr     x22, [x28, #CTX_P]
    ldr     x23, [x28, #CTX_T_STRIDE]
    ldr     x0, [x28, #CTX_X_SEC]
    mul     x1, x20, x21
    add     x24, x0, x1, lsl #3  /* x24 = xi_sec */

    /* VaR at tau1 */
    ldr     x0, [x28, #CTX_X_COL]
    mov     x1, x24
    ldr     x2, [x28, #CTX_W_ACT]
    mov     x3, x21
    mov     x4, x23
    mov     x5, x22
    ldr     x6, [x28, #CTX_O_BV1]
    mul     x7, x20, x22
    add     x6, x6, x7, lsl #3
    ldr     d0, [x28, #CTX_TAU1]
    bl      Lqr_frisch_newton
    cbz     x0, Lerr_out_nonfin

    /* VaR at tau2 */
    ldr     x0, [x28, #CTX_X_COL]
    mov     x1, x24
    ldr     x2, [x28, #CTX_W_ACT]
    mov     x3, x21
    mov     x4, x23
    mov     x5, x22
    ldr     x6, [x28, #CTX_O_BV2]
    mul     x7, x20, x22
    add     x6, x6, x7, lsl #3
    ldr     d0, [x28, #CTX_TAU2]
    bl      Lqr_frisch_newton
    cbz     x0, Lerr_out_nonfin

    /* VaR at 0.50 */
    ldr     x0, [x28, #CTX_X_COL]
    mov     x1, x24
    ldr     x2, [x28, #CTX_W_ACT]
    mov     x3, x21
    mov     x4, x23
    mov     x5, x22
    ldr     x6, [x28, #CTX_O_BV5]
    mul     x7, x20, x22
    add     x6, x6, x7, lsl #3
    ldr     d0, [x27, #C_HALF]
    bl      Lqr_frisch_newton
    cbz     x0, Lerr_out_nonfin

    /* Copy xi_sec into X_col[P] */
    ldr     x0, [x28, #CTX_X_COL]
    mul     x1, x22, x23
    add     x0, x0, x1, lsl #3
    mov     x2, #0
Lcp_xi:
    cmp     x2, x21
    b.hs    Lcp_xi_done
    ldr     d0, [x24, x2, lsl #3]
    str     d0, [x0, x2, lsl #3]
    add     x2, x2, #1
    b       Lcp_xi
Lcp_xi_done:

    /* CoVaR at tau1 (P+1 cols) */
    ldr     x0, [x28, #CTX_X_COL]
    ldr     x1, [x28, #CTX_X_SYS]
    ldr     x2, [x28, #CTX_W_ACT]
    mov     x3, x21
    mov     x4, x23
    add     x5, x22, #1
    ldr     x6, [x28, #CTX_O_BC1]
    mul     x7, x20, x5
    add     x6, x6, x7, lsl #3
    ldr     d0, [x28, #CTX_TAU1]
    bl      Lqr_frisch_newton
    cbz     x0, Lerr_out_nonfin

    /* CoVaR at tau2 (P+1 cols) */
    ldr     x0, [x28, #CTX_X_COL]
    ldr     x1, [x28, #CTX_X_SYS]
    ldr     x2, [x28, #CTX_W_ACT]
    mov     x3, x21
    mov     x4, x23
    add     x5, x22, #1
    ldr     x6, [x28, #CTX_O_BC2]
    mul     x7, x20, x5
    add     x6, x6, x7, lsl #3
    ldr     d0, [x28, #CTX_TAU2]
    bl      Lqr_frisch_newton
    cbz     x0, Lerr_out_nonfin

    /* Evaluate time-varying var_q1, var_q2, dcovar_q1, dcovar_q2 */
    ldr     x0, [x28, #CTX_O_BV1]
    mul     x7, x20, x22
    add     x8, x0, x7, lsl #3   /* bv1 */
    ldr     x0, [x28, #CTX_O_BV2]
    add     x9, x0, x7, lsl #3   /* bv2 */
    ldr     x0, [x28, #CTX_O_BV5]
    add     x10, x0, x7, lsl #3  /* bv5 */

    add     x5, x22, #1
    mul     x7, x20, x5
    ldr     x0, [x28, #CTX_O_BC1]
    add     x0, x0, x7, lsl #3
    ldr     d8, [x0, x22, lsl #3]  /* bsys1 = bc1[P] */
    ldr     x0, [x28, #CTX_O_BC2]
    add     x0, x0, x7, lsl #3
    ldr     d9, [x0, x22, lsl #3]  /* bsys2 = bc2[P] */

    mul     x7, x20, x21
    ldr     x11, [x28, #CTX_O_VQ1]
    add x11, x11, x7, lsl #3
    ldr     x12, [x28, #CTX_O_VQ2]
    add x12, x12, x7, lsl #3
    ldr     x13, [x28, #CTX_O_DC1]
    add x13, x13, x7, lsl #3
    ldr     x14, [x28, #CTX_O_DC2]
    add x14, x14, x7, lsl #3
    ldr     x15, [x28, #CTX_M_MAT]

    mov     x0, #0               /* t */
Ls1_eval_t:
    cmp     x0, x21
    b.hs    Ls1_sec_next
    fmov    d0, xzr              /* v1 */
    fmov    d1, xzr              /* v2 */
    fmov    d2, xzr              /* v5 */
    mov     x1, #0               /* j */
Ls1_eval_j:
    cmp     x1, x22
    b.hs    Ls1_eval_j_done
    ldr     d3, [x15], #8
    ldr     d4, [x8, x1, lsl #3]
    ldr     d5, [x9, x1, lsl #3]
    ldr     d6, [x10, x1, lsl #3]
    fmadd   d0, d3, d4, d0
    fmadd   d1, d3, d5, d1
    fmadd   d2, d3, d6, d2
    add     x1, x1, #1
    b       Ls1_eval_j
Ls1_eval_j_done:
    str     d0, [x11, x0, lsl #3]
    str     d1, [x12, x0, lsl #3]
    fsub    d3, d0, d2
    fmul    d3, d3, d8
    str     d3, [x13, x0, lsl #3]
    fsub    d4, d1, d2
    fmul    d4, d4, d9
    str     d4, [x14, x0, lsl #3]
    add     x0, x0, #1
    b       Ls1_eval_t

Ls1_sec_next:
    add     x20, x20, #1
    b       Ls1_sec_loop
Ls1_done:

    /* Precompute mean_m[0..P-1] once before bootstrap loop */
    ldr     x1, [x28, #CTX_T]
    ldr     x2, [x28, #CTX_P]
    ldr     x3, [x28, #CTX_M_MAT]
    scvtf   d7, x1
    ldr     d6, [x27, #C_ONE]
    fdiv    d7, d6, d7           /* 1.0 / T */
    add     x4, x28, #CTX_MEAN_M
    mov     x5, #0               /* j */
Lmean_j:
    cmp     x5, x2
    b.hs    Lmean_done
    fmov    d0, xzr
    add     x6, x3, x5, lsl #3
    lsl     x7, x2, #3
    mov     x8, #0
Lmean_t:
    cmp     x8, x1
    b.hs    Lmean_j_done
    ldr     d1, [x6]
    fadd    d0, d0, d1
    add     x6, x6, x7
    add     x8, x8, #1
    b       Lmean_t
Lmean_j_done:
    fmul    d0, d0, d7
    str     d0, [x4, x5, lsl #3]
    add     x5, x5, #1
    b       Lmean_j
Lmean_done:

    /* ========================================================================
     * Stage 2: Circular Block Bootstrap (B replications across all S sectors)
     * ======================================================================== */
    mov     x20, #0              /* x20 = b */
Lboot_b_loop:
    ldr     x0, [x28, #CTX_B]
    cmp     x20, x0
    b.hs    Lboot_done

    /* Zero w_full[0..T-1] */
    ldr     x1, [x28, #CTX_T]
    ldr     x2, [x28, #CTX_W_FULL]
    mov     x3, #0
Lboot_zw:
    cmp     x3, x1
    b.hs    Lboot_zw_done
    str     xzr, [x2, x3, lsl #3]
    add     x3, x3, #1
    b       Lboot_zw
Lboot_zw_done:

    /* Accumulate circular block multiplicities into w_full */
    ldr     x3, [x28, #CTX_NBLOCKS]
    ldr     x4, [x28, #CTX_BOOT_ST]
    mul     x5, x20, x3
    add     x4, x4, x5, lsl #2   /* starts = boot_starts + b * n_blocks */
    ldr     x5, [x28, #CTX_BLKLEN]
    ldr     d1, [x27, #C_ONE]
    mov     x6, #0               /* filled = 0 */
    mov     x7, #0               /* blk = 0 */
Lboot_blk:
    cmp     x7, x3
    b.hs    Lboot_blk_done
    cmp     x6, x1
    b.hs    Lboot_blk_done
    ldr     w8, [x4, x7, lsl #2] /* st */
    mov     x9, #0               /* k */
Lboot_blk_k:
    cmp     x9, x5
    b.hs    Lboot_blk_next
    cmp     x6, x1
    b.hs    Lboot_blk_done
    add     x10, x8, x9
    cmp     x10, x1
    b.lo    Lboot_pos_ok
    sub     x10, x10, x1
Lboot_pos_ok:
    ldr     d0, [x2, x10, lsl #3]
    fadd    d0, d0, d1
    str     d0, [x2, x10, lsl #3]
    add     x6, x6, #1
    add     x9, x9, #1
    b       Lboot_blk_k
Lboot_blk_next:
    add     x7, x7, #1
    b       Lboot_blk
Lboot_blk_done:

    /* Compact active rows (w_full[t] > 0) into w_act, X_col[0..P-1], y_act */
    ldr     x3, [x28, #CTX_P]
    ldr     x4, [x28, #CTX_T_STRIDE]
    ldr     x5, [x28, #CTX_M_MAT]
    ldr     x6, [x28, #CTX_X_COL]
    ldr     x7, [x28, #CTX_W_ACT]
    ldr     x8, [x28, #CTX_Y_ACT]
    ldr     x9, [x28, #CTX_X_SYS]
    ldr     d10, [x27, #C_ZERO]
    mov     x21, #0              /* x21 = t_act */
    mov     x10, #0              /* t */
Lboot_comp:
    cmp     x10, x1
    b.hs    Lboot_comp_done
    ldr     d0, [x2, x10, lsl #3]
    fcmp    d0, d10
    b.le    Lboot_comp_skip
    str     d0, [x7, x21, lsl #3]
    ldr     d1, [x9, x10, lsl #3]
    str     d1, [x8, x21, lsl #3]
    mul     x11, x10, x3
    add     x11, x5, x11, lsl #3  /* &M_mat[t][0] */
    mov     x12, #0               /* j */
    add     x13, x6, x21, lsl #3  /* &X_col[0][t_act] */
Lboot_comp_j:
    cmp     x12, x3
    b.hs    Lboot_comp_j_done
    ldr     d2, [x11, x12, lsl #3]
    str     d2, [x13]
    add     x13, x13, x4, lsl #3
    add     x12, x12, #1
    b       Lboot_comp_j
Lboot_comp_j_done:
    add     x21, x21, #1
Lboot_comp_skip:
    add     x10, x10, #1
    b       Lboot_comp
Lboot_comp_done:

    /* Loop s_i = 0..S-1 on compacted bootstrap draw */
    mov     x22, #0              /* x22 = s_i */
    /* Allocate small local stack for bv1[16], bv5[16], bc1[16] = 384 B */
    sub     sp, sp, #384
Lboot_sec_loop:
    ldr     x0, [x28, #CTX_S]
    cmp     x22, x0
    b.hs    Lboot_sec_done

    /* Compact X_sec[s_i] into X_col[P] */
    ldr     x1, [x28, #CTX_T]
    ldr     x2, [x28, #CTX_W_FULL]
    ldr     x3, [x28, #CTX_P]
    ldr     x4, [x28, #CTX_T_STRIDE]
    ldr     x5, [x28, #CTX_X_SEC]
    mul     x6, x22, x1
    add     x5, x5, x6, lsl #3   /* xi_sec */
    ldr     x6, [x28, #CTX_X_COL]
    mul     x7, x3, x4
    add     x23, x6, x7, lsl #3  /* x23 = col_xi = X_col[P] */
    ldr     d10, [x27, #C_ZERO]
    mov     x8, #0               /* idx */
    mov     x9, #0               /* t */
Lboot_cxi:
    cmp     x9, x1
    b.hs    Lboot_cxi_done
    ldr     d0, [x2, x9, lsl #3]
    fcmp    d0, d10
    b.le    Lboot_cxi_sk
    ldr     d1, [x5, x9, lsl #3]
    str     d1, [x23, x8, lsl #3]
    add     x8, x8, #1
Lboot_cxi_sk:
    add     x9, x9, #1
    b       Lboot_cxi
Lboot_cxi_done:

    /* VaR tau1 -> sp+0 */
    ldr     x0, [x28, #CTX_X_COL]
    mov     x1, x23
    ldr     x2, [x28, #CTX_W_ACT]
    mov     x3, x21
    ldr     x4, [x28, #CTX_T_STRIDE]
    ldr     x5, [x28, #CTX_P]
    mov     x6, sp
    ldr     d0, [x28, #CTX_TAU1]
    bl      Lqr_frisch_newton
    cbz     x0, Lerr_out_nonfin

    /* VaR 0.50 -> sp+128 */
    ldr     x0, [x28, #CTX_X_COL]
    mov     x1, x23
    ldr     x2, [x28, #CTX_W_ACT]
    mov     x3, x21
    ldr     x4, [x28, #CTX_T_STRIDE]
    ldr     x5, [x28, #CTX_P]
    add     x6, sp, #128
    ldr     d0, [x27, #C_HALF]
    bl      Lqr_frisch_newton
    cbz     x0, Lerr_out_nonfin

    /* CoVaR tau1 -> sp+256 (P+1 cols) */
    ldr     x0, [x28, #CTX_X_COL]
    ldr     x1, [x28, #CTX_Y_ACT]
    ldr     x2, [x28, #CTX_W_ACT]
    mov     x3, x21
    ldr     x4, [x28, #CTX_T_STRIDE]
    ldr     x5, [x28, #CTX_P]
    add     x5, x5, #1
    add     x6, sp, #256
    ldr     d0, [x28, #CTX_TAU1]
    bl      Lqr_frisch_newton
    cbz     x0, Lerr_out_nonfin

    /* Store boot_beta_sys and boot_dcovar */
    ldr     x5, [x28, #CTX_P]
    add     x6, sp, #256
    ldr     d2, [x6, x5, lsl #3] /* bc1[P] */
    fmov    d0, xzr              /* mean_diff */
    add     x7, x28, #CTX_MEAN_M
    mov     x8, #0
    mov     x9, sp               /* bv1 */
    add     x10, sp, #128        /* bv5 */
Lboot_md:
    cmp     x8, x5
    b.hs    Lboot_md_done
    ldr     d3, [x9, x8, lsl #3]
    ldr     d4, [x10, x8, lsl #3]
    fsub    d3, d3, d4
    ldr     d5, [x7, x8, lsl #3]
    fmadd   d0, d5, d3, d0
    add     x8, x8, #1
    b       Lboot_md
Lboot_md_done:
    fmul    d0, d0, d2           /* bc1[P] * mean_diff */
    ldr     x1, [x28, #CTX_B]
    mul     x3, x22, x1
    add     x3, x3, x20          /* s_i * B + b */
    ldr     x4, [x28, #CTX_O_BOOT_BS]
    str     d2, [x4, x3, lsl #3]
    ldr     x4, [x28, #CTX_O_BOOT_DC]
    str     d0, [x4, x3, lsl #3]

    add     x22, x22, #1
    b       Lboot_sec_loop
Lboot_sec_done:
    add     sp, sp, #384

    add     x20, x20, #1
    b       Lboot_b_loop
Lboot_done:

    isb
    mrs     x25, cntvct_el0      /* x25 = t_mid */

    /* ========================================================================
     * Stage 3: SRISK Capital Shortfall (Acharya-Engle-Richardson)
     * ======================================================================== */
    ldr     d0, [x27, #C_ONE]
    ldr     d1, [x28, #CTX_SRISK_D]
    fsub    d0, d0, d1           /* 1 - d */
    bl      Llog_safe
    fmov    d12, d0              /* d12 = log(1 - d) */
    ldr     d13, [x28, #CTX_SRISK_K]
    ldr     d14, [x27, #C_ONE]
    fsub    d14, d14, d13        /* d14 = 1 - k */

    ldr     x20, [x28, #CTX_N]
    mov     x21, #0
Lsrisk_loop:
    cmp     x21, x20
    b.hs    Lsrisk_done
    ldr     x0, [x28, #CTX_BETA]
    ldr     d0, [x0, x21, lsl #3]
    fmul    d0, d0, d12
    bl      Lexp_safe            /* d0 = exp(beta_i * log(1 - d)) = 1 - LRMES */
    ldr     d1, [x27, #C_ONE]
    fsub    d2, d1, d0           /* LRMES = 1 - (1 - LRMES) */
    ldr     x1, [x28, #CTX_O_LRMES]
    str     d2, [x1, x21, lsl #3]

    ldr     x2, [x28, #CTX_DEBT]
    ldr     d3, [x2, x21, lsl #3]
    ldr     x3, [x28, #CTX_EQUITY]
    ldr     d4, [x3, x21, lsl #3]
    fmul    d3, d13, d3          /* k * debt */
    fmul    d4, d14, d4          /* (1-k) * eq */
    fmsub   d3, d4, d0, d3       /* k*debt - (1-k)*eq*(1-LRMES) */
    ldr     d5, [x27, #C_ZERO]
    fmaxnm  d3, d3, d5
    ldr     x4, [x28, #CTX_O_SRISK]
    str     d3, [x4, x21, lsl #3]

    add     x21, x21, #1
    b       Lsrisk_loop
Lsrisk_done:

    /* ========================================================================
     * Stage 4: Eisenberg-Noe Interbank Clearing (4x8 FP64 NEON Microkernel)
     * ======================================================================== */
    bl      Leisenberg_noe_4x8
    cbz     x0, Lerr_out_nonfin

    isb
    mrs     x26, cntvct_el0      /* x26 = t_end */
    /* === TIMED COMPUTE REGION END === */

    /* Record cycle counts in output header */
    ldr     x0, [x28, #CTX_OUT_BUF]
    sub     x1, x26, x19
    str     x1, [x0, #OH_TICKS]
    sub     x1, x25, x19
    str     x1, [x0, #OH_QR_TICKS]
    sub     x1, x26, x25
    str     x1, [x0, #OH_EN_TICKS]

    /* Post-compute finiteness guard on EVERY final output double */
    add     x0, x0, #OH_SIZE
    ldr     x1, [x28, #CTX_OUT_NF64]
    bl      Lcheck_finite
    cbz     x0, Lerr_out_nonfin

    /* Write output: ftruncate(out_fd, 0) -> write loop -> checked close */
    b       Lwrite_output_and_exit

/* ============================================================================
 * Subnormal Math Probe Mode (flags == 1)
 * ============================================================================ */
Lmath_probe_mode:
    ldr     w0, [x22, #IH_N]
    cbz     w0, Lerr_dims
    mov     w1, #65536 & 0xFFFF
    movk    w1, #65536 >> 16, lsl #16
    cmp     w0, w1
    b.hi    Lerr_dims
    str     x0, [x28, #CTX_N]

    /* Expected size = 80 + 2 * N * 8 */
    lsl     x1, x0, #4
    add     x1, x1, #IH_SIZE
    ldr     x2, [x28, #CTX_IN_SIZE]
    cmp     x1, x2
    b.ne    Lerr_dims

    /* Check finiteness of 2*N input doubles */
    add     x0, x22, #IH_SIZE
    ldr     x1, [x28, #CTX_N]
    lsl     x1, x1, #1
    bl      Lcheck_finite
    cbz     x0, Lerr_in_nonfin

    /* Domain check: probe_b[i] > 0 */
    ldr     x1, [x28, #CTX_N]
    add     x0, x22, #IH_SIZE
    add     x0, x0, x1, lsl #3
    ldr     d10, [x27, #C_ZERO]
Lmp_dom:
    cbz     x1, Lmp_dom_ok
    ldr     d0, [x0], #8
    fcmp    d0, d10
    b.le    Lerr_domain
    sub     x1, x1, #1
    b       Lmp_dom
Lmp_dom_ok:
    /* Open output ONLY after probe input validation & enforce TOCTOU-free (st_dev, st_ino) guard */
    bl      Lopen_and_check_out

    /* Allocate output buffer: OH_SIZE + 2*N*8 */
    ldr     x1, [x28, #CTX_N]
    lsl     x2, x1, #1
    str     x2, [x28, #CTX_OUT_NF64]
    lsl     x3, x2, #3
    add     x3, x3, #OH_SIZE
    str     x3, [x28, #CTX_OUT_BYTES]
    mov     x5, #16383
    add     x4, x3, x5
    and     x4, x4, #~16383
    str     x4, [x28, #CTX_OUT_MAP]

    mov     x0, #0
    mov     x1, x4
    mov     x2, #PROT_RW
    mov     x3, #MAP_PRIVATE_ANON
    mov     x4, #-1
    mov     x5, #0
    mov     x16, #SYS_MMAP
    svc     #0x80
    b.cs    Lerr_mmap
    str     x0, [x28, #CTX_OUT_BUF]

    /* Fill header */
    ldr     x3, [x27, #C_OUT_MAGIC]
    str     x3, [x0, #OH_MAGIC]
    mov     w3, #1
    str     w3, [x0, #OH_VERSION]
    str     w3, [x0, #OH_FLAGS]
    ldr     x3, [x28, #CTX_N]
    str     w3, [x0, #OH_N]
    mrs     x3, cntfrq_el0
    str     x3, [x0, #OH_CNTFRQ]

    add     x20, x22, #IH_SIZE         /* probe_a */
    ldr     x21, [x28, #CTX_N]
    add     x22, x20, x21, lsl #3      /* probe_b */
    add     x23, x0, #OH_SIZE          /* out_exp */
    add     x24, x23, x21, lsl #3      /* out_log */

    isb
    mrs     x19, cntvct_el0
    mov     x25, #0
Lmp_loop:
    cmp     x25, x21
    b.hs    Lmp_done
    ldr     d0, [x20, x25, lsl #3]
    bl      Lexp_safe
    str     d0, [x23, x25, lsl #3]
    ldr     d0, [x22, x25, lsl #3]
    bl      Llog_safe
    str     d0, [x24, x25, lsl #3]
    add     x25, x25, #1
    b       Lmp_loop
Lmp_done:
    isb
    mrs     x26, cntvct_el0
    ldr     x0, [x28, #CTX_OUT_BUF]
    sub     x1, x26, x19
    str     x1, [x0, #OH_TICKS]
    str     xzr, [x0, #OH_QR_TICKS]
    str     xzr, [x0, #OH_EN_TICKS]

    add     x0, x0, #OH_SIZE
    ldr     x1, [x28, #CTX_OUT_NF64]
    bl      Lcheck_finite
    cbz     x0, Lerr_out_nonfin

Lwrite_output_and_exit:
    /* ftruncate(out_fd, 0) */
    ldr     x0, [x28, #CTX_OUT_FD]
    mov     x1, #0
    mov     x16, #SYS_FTRUNCATE
    svc     #0x80
    b.cs    Lerr_ftrunc

    /* write() loop */
    ldr     x20, [x28, #CTX_OUT_FD]
    ldr     x21, [x28, #CTX_OUT_BUF]
    ldr     x22, [x28, #CTX_OUT_BYTES]
Lwrite_loop:
    cbz     x22, Lwrite_done
    mov     x0, x20
    mov     x1, x21
    mov     x2, x22
    mov     x16, #SYS_WRITE
    svc     #0x80
    b.cs    Lwrite_err_chk
    cbz     x0, Lerr_write
    add     x21, x21, x0
    sub     x22, x22, x0
    b       Lwrite_loop
Lwrite_err_chk:
    cmp     x0, #4           /* EINTR */
    b.eq    Lwrite_loop
    b       Lerr_write

Lwrite_done:
    /* Check SYS_CLOSE(out_fd) rc */
    ldr     x0, [x28, #CTX_OUT_FD]
    mov     x16, #SYS_CLOSE
    svc     #0x80
    b.cs    Lerr_close

    mov     x0, #EXIT_OK
    b       Lsys_exit

/* Error exit stubs */
Lerr_open_in:    mov x0, #EXIT_OPEN_IN
    b Lsys_exit
Lerr_fstat_in:   mov x0, #EXIT_FSTAT_IN
    b Lsys_exit
Lerr_mmap:       mov x0, #EXIT_MMAP
    b Lsys_exit
Lerr_read:       mov x0, #EXIT_READ
    b Lsys_exit
Lerr_header:     mov x0, #EXIT_HEADER
    b Lsys_exit
Lerr_dims:       mov x0, #EXIT_DIMS
    b Lsys_exit
Lerr_domain:     mov x0, #EXIT_DOMAIN
    b Lsys_exit
Lerr_in_nonfin:  mov x0, #EXIT_INPUT_NONFINITE
    b Lsys_exit
Lerr_open_out:   mov x0, #EXIT_OPEN_OUT
    b Lsys_exit
Lerr_fstat_out:  mov x0, #EXIT_FSTAT_OUT
    b Lsys_exit
Lerr_alias:      mov x0, #EXIT_ALIAS
    b Lsys_exit
Lerr_out_nonfin: mov x0, #EXIT_OUTPUT_NONFINITE
    b Lsys_exit
Lerr_ftrunc:     mov x0, #EXIT_FTRUNCATE
    b Lsys_exit
Lerr_write:      mov x0, #EXIT_WRITE
    b Lsys_exit
Lerr_close:      mov x0, #EXIT_CLOSE
    b Lsys_exit

Lsys_exit:
    mov     x16, #SYS_EXIT
    svc     #0x80

/* ============================================================================
 * Lopen_and_check_out: deferred open(argv[2], O_WRONLY|O_CREAT, 0644) + fstat64
 * + TOCTOU-free (st_dev, st_ino) aliasing guard. Expects x19=argv, x28=ctx.
 * ============================================================================ */
Lopen_and_check_out:
    ldr     x0, [x19, #16]
    mov     x1, #O_WRONLY_CREAT
    mov     x2, #0644
    mov     x16, #SYS_OPEN
    svc     #0x80
    b.cs    Lerr_open_out
    str     x0, [x28, #CTX_OUT_FD]
    mov     x21, x0

    mov     x0, x21
    add     x1, x28, #CTX_ST_OUT
    mov     x16, #SYS_FSTAT64
    svc     #0x80
    b.cs    Lerr_fstat_out

    add     x2, x28, #CTX_ST_IN
    add     x3, x28, #CTX_ST_OUT
    ldr     w4, [x2, #STAT_ST_DEV]
    ldr     w5, [x3, #STAT_ST_DEV]
    cmp     w4, w5
    b.ne    Lopen_out_ok
    ldr     x4, [x2, #STAT_ST_INO]
    ldr     x5, [x3, #STAT_ST_INO]
    cmp     x4, x5
    b.eq    Lerr_alias
Lopen_out_ok:
    ret

/* ============================================================================
 * Lcheck_finite(ptr=x0, count=x1) -> x0 (1=all finite, 0=NaN/Inf found)
 * IEEE-754 0x7FF exponent check (unrolled 2x)
 * ============================================================================ */
Lcheck_finite:
    ldr     x2, [x27, #C_INF_MASK]
Lcf_loop2:
    cmp     x1, #2
    b.lo    Lcf_tail
    ldp     x3, x4, [x0], #16
    and     x3, x3, x2
    cmp     x3, x2
    b.eq    Lcf_fail
    and     x4, x4, x2
    cmp     x4, x2
    b.eq    Lcf_fail
    sub     x1, x1, #2
    b       Lcf_loop2
Lcf_tail:
    cbz     x1, Lcf_ok
    ldr     x3, [x0]
    and     x3, x3, x2
    cmp     x3, x2
    b.eq    Lcf_fail
Lcf_ok:
    mov     x0, #1
    ret
Lcf_fail:
    mov     x0, #0
    ret

/* ============================================================================
 * Lexp_safe(d0) -> d0 : Subnormal-safe IEEE-754 double exp(x)
 * Preserves x19..x28, d8..d15. Uses d0..d7, x0..x4.
 * ============================================================================ */
Lexp_safe:
    ldr     d1, [x27, #C_EXP_HI]
    fcmp    d0, d1
    b.gt    Lexp_ovf
    ldr     d1, [x27, #C_EXP_LO]
    fcmp    d0, d1
    b.lt    Lexp_udf

    /* kf = floor(x * inv_ln2 + 0.5) */
    ldr     d1, [x27, #C_INV_LN2]
    ldr     d2, [x27, #C_HALF]
    fmadd   d1, d0, d1, d2
    frintm  d1, d1              /* d1 = kf */
    fcvtzs  x0, d1              /* x0 = k */

    /* r = (x - kf * ln2_hi) - kf * ln2_lo */
    ldr     d2, [x27, #C_LN2_HI]
    ldr     d3, [x27, #C_LN2_LO]
    fmul    d4, d1, d2
    fsub    d4, d0, d4
    fmul    d5, d1, d3
    fsub    d4, d4, d5          /* d4 = r */

    /* Degree-11 Horner polynomial from C_EXP_POLY[9] (1/11!) down to C_EXP_POLY[0] (1/2!) */
    add     x1, x27, #C_EXP_POLY
    ldr     d5, [x1, #72]       /* 1/11! */
    mov     x2, #64
Lexp_poly:
    ldr     d6, [x1, x2]
    fmadd   d5, d5, d4, d6
    subs    x2, x2, #8
    b.ge    Lexp_poly
    /* p = 1.0 + r * (1.0 + r * d5) */
    ldr     d6, [x27, #C_ONE]
    fmadd   d5, d5, d4, d6
    fmadd   d0, d5, d4, d6      /* d0 = p */

    /* Subnormal-safe 2^k scaling */
    mov     x1, #-1022
    cmp     x0, x1
    b.lt    Lexp_subnorm
    mov     x1, #1023
    cmp     x0, x1
    b.gt    Lexp_bigk

    add     x2, x0, #1023
    lsl     x2, x2, #52
    fmov    d1, x2
    fmul    d0, d0, d1
    ret

Lexp_subnorm:
    /* Split k = -1022 + (k + 1022): multiply p * 2^(k+1022) first, then * 2^-1022 */
    add     x2, x0, #1022       /* k2 = k - (-1022) */
    add     x2, x2, #1023
    lsl     x2, x2, #52
    fmov    d1, x2
    fmul    d0, d0, d1
    mov     x3, #1              /* 2^-1022 = (1 << 52) */
    lsl     x3, x3, #52
    fmov    d2, x3
    fmul    d0, d0, d2
    ret

Lexp_bigk:
    sub     x2, x0, #1023
    add     x2, x2, #1023
    lsl     x2, x2, #52
    fmov    d1, x2
    fmul    d0, d0, d1
    mov     x3, #2046
    lsl     x3, x3, #52
    fmov    d2, x3
    fmul    d0, d0, d2
    ret

Lexp_ovf:
    ldr     d0, [x27, #C_INF_MASK]
    ret
Lexp_udf:
    ldr     d0, [x27, #C_ZERO]
    ret

/* ============================================================================
 * Llog_safe(d0) -> d0 : Subnormal-safe IEEE-754 double log(x) for x > 0
 * Preserves x19..x28, d8..d15. Uses d0..d7, x0..x4.
 * ============================================================================ */
Llog_safe:
    ldr     d1, [x27, #C_ZERO]
    fcmp    d0, d1
    b.le    Llog_nan
    fmov    x0, d0
    ldr     x1, [x27, #C_INF_MASK]
    and     x2, x0, x1
    cmp     x2, x1
    b.eq    Llog_nan

    mov     x3, #0              /* exp_adj = 0 */
    cbnz    x2, Llog_norm
    /* Subnormal: multiply by 2^54 and set exp_adj = -54 */
    ldr     d2, [x27, #C_2P54]
    fmul    d0, d0, d2
    fmov    x0, d0
    mov     x3, #-54
Llog_norm:
    lsr     x2, x0, #52
    and     x2, x2, #0x7FF
    sub     x2, x2, #1023
    add     x2, x2, x3          /* x2 = e */

    /* Extract mantissa in [1, 2) */
    mov     x4, #0x3FF
    lsl     x4, x4, #52
    and     x0, x0, #0x000FFFFFFFFFFFFF
    orr     x0, x0, x4
    fmov    d0, x0              /* d0 = m */

    ldr     d1, [x27, #C_SQRT2]
    fcmp    d0, d1
    b.le    Llog_m_ok
    ldr     d2, [x27, #C_HALF]
    fmul    d0, d0, d2
    add     x2, x2, #1
Llog_m_ok:
    ldr     d1, [x27, #C_ONE]
    fsub    d3, d0, d1          /* m - 1 */
    fadd    d4, d0, d1          /* m + 1 */
    fdiv    d3, d3, d4          /* d3 = t */
    fmul    d4, d3, d3          /* d4 = t^2 */

    /* Horner poly: 1 + t2*(1/3 + t2*(1/5 + ... + t2*(1/15))) */
    add     x1, x27, #C_LOG_POLY
    ldr     d5, [x1, #48]       /* 1/15 */
    mov     x4, #40
Llog_poly:
    ldr     d6, [x1, x4]
    fmadd   d5, d5, d4, d6
    subs    x4, x4, #8
    b.ge    Llog_poly
    fmadd   d5, d5, d4, d1      /* poly */

    ldr     d6, [x27, #C_TWO]
    fmul    d3, d3, d6          /* 2*t */
    fmul    d3, d3, d5          /* 2*t*poly */

    scvtf   d4, x2              /* ef = (double)e */
    ldr     d5, [x27, #C_LN2_LO]
    ldr     d6, [x27, #C_LN2_HI]
    fmadd   d3, d4, d5, d3
    fmadd   d0, d4, d6, d3
    ret
Llog_nan:
    ldr     d0, [x27, #C_QNAN]
    ret

/* ============================================================================
 * Lcholesky_factor(H=x0, L=x1, p=x2) -> x0 (1=ok, 0=fail)
 * Small SPD p x p (p <= 12) with adaptive diagonal regularization
 * ============================================================================ */
Lcholesky_factor:
    /* Find diag_max = max(1.0, max_i H[i*p + i]) */
    ldr     d0, [x27, #C_ONE]
    mov     x3, #0
    add     x4, x2, #1          /* p + 1 */
Lchol_dmax:
    cmp     x3, x2
    b.hs    Lchol_dmax_done
    mul     x5, x3, x4
    ldr     d1, [x0, x5, lsl #3]
    fmaxnm  d0, d0, d1
    add     x3, x3, #1
    b       Lchol_dmax
Lchol_dmax_done:
    /* Attempt 0 uses reg = 0.0 (unregularized Cholesky); retries use 1e-15 * diag_max * 100^(attempt-1) */
    ldr     d1, [x27, #C_1E_14]
    ldr     d2, [x27, #C_100]
    fmul    d5, d0, d1          /* d5 = 1e-14 * diag_max */
    ldr     d6, [x27, #C_ZERO]
    fmov    d7, xzr             /* d7 = reg = 0.0 on attempt 0 */
    mov     x12, #0             /* attempt = 0..7 */

Lchol_attempt:
    /* Zero L (p*p doubles) */
    mul     x3, x2, x2
    mov     x4, #0
Lchol_z:
    cmp     x4, x3
    b.hs    Lchol_z_done
    str     xzr, [x1, x4, lsl #3]
    add     x4, x4, #1
    b       Lchol_z
Lchol_z_done:

    mov     x3, #0              /* i = 0..p-1 */
Lchol_i:
    cmp     x3, x2
    b.hs    Lchol_success
    mov     x4, #0              /* j = 0..i */
    mul     x8, x3, x2          /* i*p */
Lchol_j:
    cmp     x4, x3
    b.hi    Lchol_i_next
    add     x5, x8, x4
    ldr     d0, [x0, x5, lsl #3] /* sum = H[i*p + j] */
    cmp     x3, x4
    b.ne    Lchol_noreg
    fadd    d0, d0, d7
Lchol_noreg:
    mul     x9, x4, x2          /* j*p */
    mov     x6, #0              /* k = 0..j-1 */
Lchol_k:
    cmp     x6, x4
    b.hs    Lchol_k_done
    add     x10, x8, x6
    add     x11, x9, x6
    ldr     d1, [x1, x10, lsl #3]
    ldr     d2, [x1, x11, lsl #3]
    fmul    d1, d1, d2
    fsub    d0, d0, d1
    add     x6, x6, #1
    b       Lchol_k
Lchol_k_done:
    cmp     x3, x4
    b.ne    Lchol_offdiag
    fcmp    d0, d6
    b.le    Lchol_retry
    fsqrt   d0, d0
    str     d0, [x1, x5, lsl #3]
    b       Lchol_j_next
Lchol_offdiag:
    add     x10, x9, x4         /* j*p + j */
    ldr     d1, [x1, x10, lsl #3]
    fdiv    d0, d0, d1
    str     d0, [x1, x5, lsl #3]
Lchol_j_next:
    add     x4, x4, #1
    b       Lchol_j
Lchol_i_next:
    add     x3, x3, #1
    b       Lchol_i

Lchol_retry:
    cbnz    x12, Lchol_retry_mul
    /* First retry (attempt 0 -> 1): reg = 1e-15 * diag_max = d5 / 10 (or d5 * 0.1) */
    ldr     d1, [x27, #C_100]
    fsqrt   d1, d1              /* 10.0 */
    fdiv    d7, d5, d1          /* 1e-15 * diag_max */
    b       Lchol_retry_inc
Lchol_retry_mul:
    ldr     d1, [x27, #C_100]
    fmul    d7, d7, d1
Lchol_retry_inc:
    add     x12, x12, #1
    cmp     x12, #8
    b.lo    Lchol_attempt
    mov     x0, #0
    ret
Lchol_success:
    mov     x0, #1
    ret

/* ============================================================================
 * Lcholesky_solve(L=x0, rhs=x1, sol=x2, p=x3)
 * Forward and backward substitution using 128-byte tmp on stack
 * ============================================================================ */
Lcholesky_solve:
    sub     sp, sp, #128
    /* Forward solve: L * tmp = rhs */
    mov     x4, #0              /* i */
Lcs_fwd_i:
    cmp     x4, x3
    b.hs    Lcs_bwd_start
    ldr     d0, [x1, x4, lsl #3]
    mul     x5, x4, x3          /* i*p */
    mov     x6, #0              /* k */
Lcs_fwd_k:
    cmp     x6, x4
    b.hs    Lcs_fwd_k_done
    add     x7, x5, x6
    ldr     d1, [x0, x7, lsl #3]
    ldr     d2, [sp, x6, lsl #3]
    fmul    d1, d1, d2
    fsub    d0, d0, d1
    add     x6, x6, #1
    b       Lcs_fwd_k
Lcs_fwd_k_done:
    add     x7, x5, x4
    ldr     d1, [x0, x7, lsl #3]
    fdiv    d0, d0, d1
    str     d0, [sp, x4, lsl #3]
    add     x4, x4, #1
    b       Lcs_fwd_i

Lcs_bwd_start:
    /* Backward solve: L^T * sol = tmp */
    subs    x4, x3, #1          /* i = p - 1 .. 0 */
    b.lt    Lcs_done
Lcs_bwd_i:
    ldr     d0, [sp, x4, lsl #3]
    add     x6, x4, #1          /* k = i+1..p-1 */
Lcs_bwd_k:
    cmp     x6, x3
    b.hs    Lcs_bwd_k_done
    mul     x7, x6, x3
    add     x7, x7, x4          /* k*p + i */
    ldr     d1, [x0, x7, lsl #3]
    ldr     d2, [x2, x6, lsl #3]
    fmul    d1, d1, d2
    fsub    d0, d0, d1
    add     x6, x6, #1
    b       Lcs_bwd_k
Lcs_bwd_k_done:
    mul     x7, x4, x3
    add     x7, x7, x4
    ldr     d1, [x0, x7, lsl #3]
    fdiv    d0, d0, d1
    str     d0, [x2, x4, lsl #3]
    subs    x4, x4, #1
    b.ge    Lcs_bwd_i
Lcs_done:
    add     sp, sp, #128
    ret

/* ============================================================================
 * Lgemv_X_beta(X_col=x0, beta=x1, out=x2, t_act=x3, t_stride=x4, p=x5)
 * FUSED SINGLE-PASS NEON FP64 GEMV (4 doubles/iter, indexed fmla.2d, ZERO extra out stores!)
 * Specialized zero-spill fast paths for p == 8 and p == 9 + clean general path.
 * ============================================================================ */
Lgemv_X_beta:
    lsl     x16, x4, #3         /* col_bytes = t_stride * 8 */
    cmp     x5, #8
    b.eq    Lgemv_p8
    cmp     x5, #9
    b.eq    Lgemv_p9

    /* General p path: 4 doubles/iter single-pass */
    mov     x6, #0              /* byte_off = 0 */
    lsl     x7, x3, #3          /* end_bytes */
    and     x8, x7, #~31        /* vec4_end */
Lgemv_g4:
    cmp     x6, x8
    b.hs    Lgemv_gtail
    movi    v24.2d, #0
    movi    v25.2d, #0
    mov     x9, #0              /* j */
    add     x10, x0, x6         /* &X_col[0][t] */
Lgemv_g4_j:
    cmp     x9, x5
    b.hs    Lgemv_g4_st
    ldr     d16, [x1, x9, lsl #3]
    ldp     q0, q1, [x10]
    fmla    v24.2d, v0.2d, v16.d[0]
    fmla    v25.2d, v1.2d, v16.d[0]
    add     x10, x10, x16
    add     x9, x9, #1
    b       Lgemv_g4_j
Lgemv_g4_st:
    add     x11, x2, x6
    stp     q24, q25, [x11]
    add     x6, x6, #32
    b       Lgemv_g4
Lgemv_gtail:
    cmp     x6, x7
    b.hs    Lgemv_ret
    fmov    d0, xzr
    mov     x9, #0
    mov     x10, x0
Lgemv_gt_j:
    cmp     x9, x5
    b.hs    Lgemv_gt_st
    ldr     d1, [x10, x6]
    ldr     d2, [x1, x9, lsl #3]
    fmadd   d0, d1, d2, d0
    add     x10, x10, x16
    add     x9, x9, #1
    b       Lgemv_gt_j
Lgemv_gt_st:
    str     d0, [x2, x6]
    add     x6, x6, #8
    b       Lgemv_gtail
Lgemv_ret:
    ret

    /* Ultra-fast P=8 fused single-pass GEMV: post-indexed ldp/stp, 8 col ptrs in x6..x13, betas in v16..v19 */
Lgemv_p8:
    ldp     q16, q17, [x1]
    ldp     q18, q19, [x1, #32]
    mov     x6, x0
    add     x7, x6, x16
    add     x8, x7, x16
    add     x9, x8, x16
    add     x10, x9, x16
    add     x11, x10, x16
    add     x12, x11, x16
    add     x13, x12, x16
    mov     x14, x2             /* out_ptr */
    lsr     x15, x3, #2         /* n_vec4 = t_act / 4 */
    and     x17, x3, #3         /* tail count = t_act % 4 */
Lgemv_p8_loop:
    cbz     x15, Lgemv_p8_tail
    ldp     q0, q1, [x6], #32
    ldp     q2, q3, [x7], #32
    fmul    v24.2d, v0.2d, v16.d[0]
    fmul    v25.2d, v1.2d, v16.d[0]
    ldp     q0, q1, [x8], #32
    fmla    v24.2d, v2.2d, v16.d[1]
    fmla    v25.2d, v3.2d, v16.d[1]
    ldp     q2, q3, [x9], #32
    fmla    v24.2d, v0.2d, v17.d[0]
    fmla    v25.2d, v1.2d, v17.d[0]
    ldp     q0, q1, [x10], #32
    fmla    v24.2d, v2.2d, v17.d[1]
    fmla    v25.2d, v3.2d, v17.d[1]
    ldp     q2, q3, [x11], #32
    fmla    v24.2d, v0.2d, v18.d[0]
    fmla    v25.2d, v1.2d, v18.d[0]
    ldp     q0, q1, [x12], #32
    fmla    v24.2d, v2.2d, v18.d[1]
    fmla    v25.2d, v3.2d, v18.d[1]
    ldp     q2, q3, [x13], #32
    fmla    v24.2d, v0.2d, v19.d[0]
    fmla    v25.2d, v1.2d, v19.d[0]
    fmla    v24.2d, v2.2d, v19.d[1]
    fmla    v25.2d, v3.2d, v19.d[1]
    stp     q24, q25, [x14], #32
    sub     x15, x15, #1
    b       Lgemv_p8_loop
Lgemv_p8_tail:
    cbz     x17, Lgemv_ret
    ldr     d0, [x6], #8
    ldr d4, [x1, #0]
    fmul d24, d0, d4
    ldr     d1, [x7], #8
    ldr d5, [x1, #8]
    fmadd d24, d1, d5, d24
    ldr     d0, [x8], #8
    ldr d4, [x1, #16]
    fmadd d24, d0, d4, d24
    ldr     d1, [x9], #8
    ldr d5, [x1, #24]
    fmadd d24, d1, d5, d24
    ldr     d0, [x10], #8
    ldr d4, [x1, #32]
    fmadd d24, d0, d4, d24
    ldr     d1, [x11], #8
    ldr d5, [x1, #40]
    fmadd d24, d1, d5, d24
    ldr     d0, [x12], #8
    ldr d4, [x1, #48]
    fmadd d24, d0, d4, d24
    ldr     d1, [x13], #8
    ldr d5, [x1, #56]
    fmadd d24, d1, d5, d24
    str     d24, [x14], #8
    sub     x17, x17, #1
    b       Lgemv_p8_tail

    /* Ultra-fast P=9 fused single-pass GEMV: post-indexed ldp/stp, 9 col ptrs (x6..x13 + x16=col8) */
Lgemv_p9:
    ldp     q16, q17, [x1]
    ldp     q18, q19, [x1, #32]
    ldr     d20, [x1, #64]
    mov     x6, x0
    add     x7, x6, x16
    add     x8, x7, x16
    add     x9, x8, x16
    add     x10, x9, x16
    add     x11, x10, x16
    add     x12, x11, x16
    add     x13, x12, x16
    add     x16, x13, x16       /* col 8 */
    mov     x14, x2             /* out_ptr */
    lsr     x15, x3, #2         /* n_vec4 */
    and     x17, x3, #3         /* tail */
Lgemv_p9_loop:
    cbz     x15, Lgemv_p9_tail
    ldp     q0, q1, [x6], #32
    ldp     q2, q3, [x7], #32
    fmul    v24.2d, v0.2d, v16.d[0]
    fmul    v25.2d, v1.2d, v16.d[0]
    ldp     q0, q1, [x8], #32
    fmla    v24.2d, v2.2d, v16.d[1]
    fmla    v25.2d, v3.2d, v16.d[1]
    ldp     q2, q3, [x9], #32
    fmla    v24.2d, v0.2d, v17.d[0]
    fmla    v25.2d, v1.2d, v17.d[0]
    ldp     q0, q1, [x10], #32
    fmla    v24.2d, v2.2d, v17.d[1]
    fmla    v25.2d, v3.2d, v17.d[1]
    ldp     q2, q3, [x11], #32
    fmla    v24.2d, v0.2d, v18.d[0]
    fmla    v25.2d, v1.2d, v18.d[0]
    ldp     q0, q1, [x12], #32
    fmla    v24.2d, v2.2d, v18.d[1]
    fmla    v25.2d, v3.2d, v18.d[1]
    ldp     q2, q3, [x13], #32
    fmla    v24.2d, v0.2d, v19.d[0]
    fmla    v25.2d, v1.2d, v19.d[0]
    ldp     q0, q1, [x16], #32
    fmla    v24.2d, v2.2d, v19.d[1]
    fmla    v25.2d, v3.2d, v19.d[1]
    fmla    v24.2d, v0.2d, v20.d[0]
    fmla    v25.2d, v1.2d, v20.d[0]
    stp     q24, q25, [x14], #32
    sub     x15, x15, #1
    b       Lgemv_p9_loop
Lgemv_p9_tail:
    cbz     x17, Lgemv_ret
    ldr     d0, [x6], #8
    ldr d4, [x1, #0]
    fmul d24, d0, d4
    ldr     d1, [x7], #8
    ldr d5, [x1, #8]
    fmadd d24, d1, d5, d24
    ldr     d0, [x8], #8
    ldr d4, [x1, #16]
    fmadd d24, d0, d4, d24
    ldr     d1, [x9], #8
    ldr d5, [x1, #24]
    fmadd d24, d1, d5, d24
    ldr     d0, [x10], #8
    ldr d4, [x1, #32]
    fmadd d24, d0, d4, d24
    ldr     d1, [x11], #8
    ldr d5, [x1, #40]
    fmadd d24, d1, d5, d24
    ldr     d0, [x12], #8
    ldr d4, [x1, #48]
    fmadd d24, d0, d4, d24
    ldr     d1, [x13], #8
    ldr d5, [x1, #56]
    fmadd d24, d1, d5, d24
    ldr     d0, [x16], #8
    ldr d4, [x1, #64]
    fmadd d24, d0, d4, d24
    str     d24, [x14], #8
    sub     x17, x17, #1
    b       Lgemv_p9_tail

/* ============================================================================
 * Lgram_sym_4x4(XQ=x0, X=x1, H=x2, t_act=x3, t_stride=x4, p=x5)
 * REGISTER-BLOCKED 4x4 NEON FP64 SYRK/GEMM MICROKERNEL (16 accs v16..v31, ZERO SPILLS!)
 * For p=8: 3 streaming passes total (tri 0..3, rect 0..3x4..7, tri 4..7) instead of 36 dots!
 * For p=9: those 3 passes + 1 single-pass row-8 (9 accs) instead of 45 dots!
 * ============================================================================ */
Lgram_sym_4x4:
    stp     x29, x30, [sp, #-48]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]

    lsl     x19, x4, #3         /* x19 = col_bytes = t_stride * 8 */
    cmp     x5, #8
    b.eq    Lgram_fast_89
    cmp     x5, #9
    b.eq    Lgram_fast_89

    /* Clean NEON general path for p not in {8, 9} */
    mov     x20, #0             /* j */
Lgram_gen_j:
    cmp     x20, x5
    b.hs    Lgram_exit
    mov     x21, x20            /* k = j..p-1 */
Lgram_gen_k:
    cmp     x21, x5
    b.hs    Lgram_gen_jn
    mul     x6, x20, x19
    add     x6, x0, x6          /* XQ[j] (reset per k!) */
    mul     x7, x21, x19
    add     x7, x1, x7          /* X[k] */
    movi    v16.2d, #0
    movi    v17.2d, #0
    lsr     x8, x3, #2          /* n_vec4 */
    and     x9, x3, #3          /* tail */
Lgram_gd4:
    cbz     x8, Lgram_gdt
    ldp     q0, q1, [x6], #32
    ldp     q2, q3, [x7], #32
    fmla    v16.2d, v0.2d, v2.2d
    fmla    v17.2d, v1.2d, v3.2d
    sub     x8, x8, #1
    b       Lgram_gd4
Lgram_gdt:
    fadd    v16.2d, v16.2d, v17.2d
    faddp   d16, v16.2d
Lgram_gds:
    cbz     x9, Lgram_gds_done
    ldr     d0, [x6], #8
    ldr     d1, [x7], #8
    fmadd   d16, d0, d1, d16
    sub     x9, x9, #1
    b       Lgram_gds
Lgram_gds_done:
    mul     x11, x20, x5
    add     x11, x11, x21
    str     d16, [x2, x11, lsl #3]
    mul     x11, x21, x5
    add     x11, x11, x20
    str     d16, [x2, x11, lsl #3]
    add     x21, x21, #1
    b       Lgram_gen_k
Lgram_gen_jn:
    add     x20, x20, #1
    b       Lgram_gen_j

Lgram_fast_89:
    /* --- Pass 1: 4x4 Upper-Triangle block (0..3, 0..3) — 10 accumulators v16..v25 --- */
    mov     x6, x0              /* XQ0 */
    add     x7, x6, x19         /* XQ1 */
    add     x8, x7, x19         /* XQ2 */
    add     x9, x8, x19         /* XQ3 */
    mov     x10, x1             /* X0 */
    add     x11, x10, x19       /* X1 */
    add     x12, x11, x19       /* X2 */
    add     x13, x12, x19       /* X3 */
    bl      Lgram_tri4_kernel
    /* Store 10 upper-tri elements at block (0, 0) */
    mov     x20, #0
    mov     x21, #0
    bl      Lgram_store_tri4

    /* --- Pass 2: 4x4 Rectangle block (0..3, 4..7) — 16 accumulators v16..v31 --- */
    mov     x6, x0              /* XQ0..3 */
    add     x7, x6, x19
    add     x8, x7, x19
    add     x9, x8, x19
    add     x10, x1, x19, lsl #2 /* X4..7 */
    add     x11, x10, x19
    add     x12, x11, x19
    add     x13, x12, x19
    bl      Lgram_rect4x4_kernel
    /* Store 16 rect elements at (0..3, 4..7) and transpose (4..7, 0..3) */
    bl      Lgram_store_rect04

    /* --- Pass 3: 4x4 Upper-Triangle block (4..7, 4..7) — 10 accumulators v16..v25 --- */
    add     x6, x0, x19, lsl #2 /* XQ4..7 */
    add     x7, x6, x19
    add     x8, x7, x19
    add     x9, x8, x19
    add     x10, x1, x19, lsl #2 /* X4..7 */
    add     x11, x10, x19
    add     x12, x11, x19
    add     x13, x12, x19
    bl      Lgram_tri4_kernel
    mov     x20, #4
    mov     x21, #4
    bl      Lgram_store_tri4

    cmp     x5, #9
    b.ne    Lgram_exit

    /* --- Pass 4 (P == 9): Row 8 vs Cols 0..8 in ONE pass (9 accumulators v16..v24) --- */
    add     x6, x0, x19, lsl #3 /* XQ[8] */
    mov     x7, x1              /* X0 */
    add     x8, x7, x19         /* X1 */
    add     x9, x8, x19         /* X2 */
    add     x10, x9, x19        /* X3 */
    add     x11, x10, x19       /* X4 */
    add     x12, x11, x19       /* X5 */
    add     x13, x12, x19       /* X6 */
    add     x14, x13, x19       /* X7 */
    add     x15, x14, x19       /* X8 */

    movi    v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi    v19.2d, #0
    movi v20.2d, #0
    movi v21.2d, #0
    movi    v22.2d, #0
    movi v23.2d, #0
    movi v24.2d, #0

    mov     x16, #0
    lsl     x17, x3, #3
    and     x22, x17, #~15
Lgram_r8_v:
    cmp     x16, x22
    b.hs    Lgram_r8_s
    ldr     q0, [x6, x16]       /* XQ[8] */
    ldr     q1, [x7, x16]
    fmla v16.2d, v0.2d, v1.2d
    ldr     q2, [x8, x16]
    fmla v17.2d, v0.2d, v2.2d
    ldr     q3, [x9, x16]
    fmla v18.2d, v0.2d, v3.2d
    ldr     q4, [x10, x16]
    fmla v19.2d, v0.2d, v4.2d
    ldr     q5, [x11, x16]
    fmla v20.2d, v0.2d, v5.2d
    ldr     q6, [x12, x16]
    fmla v21.2d, v0.2d, v6.2d
    ldr     q7, [x13, x16]
    fmla v22.2d, v0.2d, v7.2d
    ldr     q1, [x14, x16]
    fmla v23.2d, v0.2d, v1.2d
    ldr     q2, [x15, x16]
    fmla v24.2d, v0.2d, v2.2d
    add     x16, x16, #16
    b       Lgram_r8_v
Lgram_r8_s:
    faddp   d16, v16.2d
    faddp d17, v17.2d
    faddp d18, v18.2d
    faddp   d19, v19.2d
    faddp d20, v20.2d
    faddp d21, v21.2d
    faddp   d22, v22.2d
    faddp d23, v23.2d
    faddp d24, v24.2d
    cmp     x16, x17
    b.hs    Lgram_r8_st
    ldr     d0, [x6, x16]
    ldr     d1, [x7, x16]
    fmadd d16, d0, d1, d16
    ldr     d1, [x8, x16]
    fmadd d17, d0, d1, d17
    ldr     d1, [x9, x16]
    fmadd d18, d0, d1, d18
    ldr     d1, [x10, x16]
    fmadd d19, d0, d1, d19
    ldr     d1, [x11, x16]
    fmadd d20, d0, d1, d20
    ldr     d1, [x12, x16]
    fmadd d21, d0, d1, d21
    ldr     d1, [x13, x16]
    fmadd d22, d0, d1, d22
    ldr     d1, [x14, x16]
    fmadd d23, d0, d1, d23
    ldr     d1, [x15, x16]
    fmadd d24, d0, d1, d24
Lgram_r8_st:
    /* H[8*9 + c] and H[c*9 + 8] for c = 0..8 */
    add     x7, x2, #72*8       /* &H[8][0] */
    str     d16, [x7, #0]
    str d16, [x2, #8*8]
    str     d17, [x7, #8]
    str d17, [x2, #17*8]
    str     d18, [x7, #16]
    str d18, [x2, #26*8]
    str     d19, [x7, #24]
    str d19, [x2, #35*8]
    str     d20, [x7, #32]
    str d20, [x2, #44*8]
    str     d21, [x7, #40]
    str d21, [x2, #53*8]
    str     d22, [x7, #48]
    str d22, [x2, #62*8]
    str     d23, [x7, #56]
    str d23, [x2, #71*8]
    str     d24, [x7, #64]

Lgram_exit:
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

/* Inner helper: 4x4 Upper Triangle (x6..x9 = XQ0..3, x10..x13 = X0..3, x3 = t_act) -> d16..d25 */
Lgram_tri4_kernel:
    movi    v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
    movi    v20.2d, #0
    movi v21.2d, #0
    movi v22.2d, #0
    movi    v23.2d, #0
    movi v24.2d, #0
    movi    v25.2d, #0
    mov     x14, #0
    lsl     x15, x3, #3
    and     x16, x15, #~15
Ltri4_v:
    cmp     x14, x16
    b.hs    Ltri4_s
    ldr     q0, [x6, x14]
    ldr q4, [x10, x14]
    ldr     q1, [x7, x14]
    ldr q5, [x11, x14]
    ldr     q2, [x8, x14]
    ldr q6, [x12, x14]
    ldr     q3, [x9, x14]
    ldr q7, [x13, x14]
    /* Row 0: (0,0)(0,1)(0,2)(0,3) -> v16..v19 */
    fmla    v16.2d, v0.2d, v4.2d
    fmla    v17.2d, v0.2d, v5.2d
    fmla    v18.2d, v0.2d, v6.2d
    fmla    v19.2d, v0.2d, v7.2d
    /* Row 1: (1,1)(1,2)(1,3) -> v20..v22 */
    fmla    v20.2d, v1.2d, v5.2d
    fmla    v21.2d, v1.2d, v6.2d
    fmla    v22.2d, v1.2d, v7.2d
    /* Row 2: (2,2)(2,3) -> v23..v24 */
    fmla    v23.2d, v2.2d, v6.2d
    fmla    v24.2d, v2.2d, v7.2d
    /* Row 3: (3,3) -> v25 */
    fmla    v25.2d, v3.2d, v7.2d
    add     x14, x14, #16
    b       Ltri4_v
Ltri4_s:
    faddp   d16, v16.2d
    faddp d17, v17.2d
    faddp d18, v18.2d
    faddp d19, v19.2d
    faddp   d20, v20.2d
    faddp d21, v21.2d
    faddp d22, v22.2d
    faddp   d23, v23.2d
    faddp d24, v24.2d
    faddp   d25, v25.2d
    cmp     x14, x15
    b.hs    Ltri4_ret
    ldr     d0, [x6, x14]
    ldr d4, [x10, x14]
    ldr     d1, [x7, x14]
    ldr d5, [x11, x14]
    ldr     d2, [x8, x14]
    ldr d6, [x12, x14]
    ldr     d3, [x9, x14]
    ldr d7, [x13, x14]
    fmadd   d16, d0, d4, d16
    fmadd d17, d0, d5, d17
    fmadd d18, d0, d6, d18
    fmadd d19, d0, d7, d19
    fmadd   d20, d1, d5, d20
    fmadd d21, d1, d6, d21
    fmadd d22, d1, d7, d22
    fmadd   d23, d2, d6, d23
    fmadd d24, d2, d7, d24
    fmadd   d25, d3, d7, d25
Ltri4_ret:
    ret

/* Store 10 tri4 results d16..d25 symmetrically into H (x2) with row stride p (x5), offset (x20, x21) */
Lgram_store_tri4:
    lsl     x14, x5, #3         /* row_bytes = p * 8 */
    mul     x15, x20, x5
    add     x15, x15, x21
    add     x15, x2, x15, lsl #3 /* r0 = &H[j0][j0] */
    add     x16, x15, x14        /* r1 */
    add     x17, x16, x14        /* r2 */
    add     x22, x17, x14        /* r3 */
    str     d16, [x15, #0]
    str     d17, [x15, #8]
    str d17, [x16, #0]
    str     d18, [x15, #16]
    str d18, [x17, #0]
    str     d19, [x15, #24]
    str d19, [x22, #0]
    str     d20, [x16, #8]
    str     d21, [x16, #16]
    str d21, [x17, #8]
    str     d22, [x16, #24]
    str d22, [x22, #8]
    str     d23, [x17, #16]
    str     d24, [x17, #24]
    str d24, [x22, #16]
    str     d25, [x22, #24]
    ret

/* Inner helper: 4x4 Rectangle (x6..x9 = XQ0..3, x10..x13 = X4..7, x3 = t_act) -> 16 accs d16..d31 */
Lgram_rect4x4_kernel:
    movi    v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
    movi    v20.2d, #0
    movi v21.2d, #0
    movi v22.2d, #0
    movi v23.2d, #0
    movi    v24.2d, #0
    movi v25.2d, #0
    movi v26.2d, #0
    movi v27.2d, #0
    movi    v28.2d, #0
    movi v29.2d, #0
    movi v30.2d, #0
    movi v31.2d, #0
    mov     x14, #0
    lsl     x15, x3, #3
    and     x16, x15, #~15
Lrect4_v:
    cmp     x14, x16
    b.hs    Lrect4_s
    ldr     q0, [x6, x14]
    ldr q4, [x10, x14]
    ldr     q1, [x7, x14]
    ldr q5, [x11, x14]
    ldr     q2, [x8, x14]
    ldr q6, [x12, x14]
    ldr     q3, [x9, x14]
    ldr q7, [x13, x14]
    /* 16 independent FP64 NEON FMAs per 8 loads = zero stalls, zero spills! */
    fmla    v16.2d, v0.2d, v4.2d
    fmla v17.2d, v0.2d, v5.2d
    fmla v18.2d, v0.2d, v6.2d
    fmla v19.2d, v0.2d, v7.2d
    fmla    v20.2d, v1.2d, v4.2d
    fmla v21.2d, v1.2d, v5.2d
    fmla v22.2d, v1.2d, v6.2d
    fmla v23.2d, v1.2d, v7.2d
    fmla    v24.2d, v2.2d, v4.2d
    fmla v25.2d, v2.2d, v5.2d
    fmla v26.2d, v2.2d, v6.2d
    fmla v27.2d, v2.2d, v7.2d
    fmla    v28.2d, v3.2d, v4.2d
    fmla v29.2d, v3.2d, v5.2d
    fmla v30.2d, v3.2d, v6.2d
    fmla v31.2d, v3.2d, v7.2d
    add     x14, x14, #16
    b       Lrect4_v
Lrect4_s:
    faddp   d16, v16.2d
    faddp d17, v17.2d
    faddp d18, v18.2d
    faddp d19, v19.2d
    faddp   d20, v20.2d
    faddp d21, v21.2d
    faddp d22, v22.2d
    faddp d23, v23.2d
    faddp   d24, v24.2d
    faddp d25, v25.2d
    faddp d26, v26.2d
    faddp d27, v27.2d
    faddp   d28, v28.2d
    faddp d29, v29.2d
    faddp d30, v30.2d
    faddp d31, v31.2d
    cmp     x14, x15
    b.hs    Lrect4_ret
    ldr     d0, [x6, x14]
    ldr d4, [x10, x14]
    ldr     d1, [x7, x14]
    ldr d5, [x11, x14]
    ldr     d2, [x8, x14]
    ldr d6, [x12, x14]
    ldr     d3, [x9, x14]
    ldr d7, [x13, x14]
    fmadd   d16, d0, d4, d16
    fmadd d17, d0, d5, d17
    fmadd d18, d0, d6, d18
    fmadd d19, d0, d7, d19
    fmadd   d20, d1, d4, d20
    fmadd d21, d1, d5, d21
    fmadd d22, d1, d6, d22
    fmadd d23, d1, d7, d23
    fmadd   d24, d2, d4, d24
    fmadd d25, d2, d5, d25
    fmadd d26, d2, d6, d26
    fmadd d27, d2, d7, d27
    fmadd   d28, d3, d4, d28
    fmadd d29, d3, d5, d29
    fmadd d30, d3, d6, d30
    fmadd d31, d3, d7, d31
Lrect4_ret:
    ret

/* Store 16 rect4x4 results d16..d31 to H[0..3][4..7] and H[4..7][0..3] */
Lgram_store_rect04:
    lsl     x14, x5, #3          /* row_bytes */
    add     x15, x2, #32         /* &H[0][4] */
    add     x16, x15, x14        /* &H[1][4] */
    add     x17, x16, x14        /* &H[2][4] */
    add     x22, x17, x14        /* &H[3][4] */
    str     d16, [x15, #0]
    str d17, [x15, #8]
    str d18, [x15, #16]
    str d19, [x15, #24]
    str     d20, [x16, #0]
    str d21, [x16, #8]
    str d22, [x16, #16]
    str d23, [x16, #24]
    str     d24, [x17, #0]
    str d25, [x17, #8]
    str d26, [x17, #16]
    str d27, [x17, #24]
    str     d28, [x22, #0]
    str d29, [x22, #8]
    str d30, [x22, #16]
    str d31, [x22, #24]
    /* Transpose H[4..7][0..3] */
    add     x15, x2, x14, lsl #2 /* &H[4][0] */
    add     x16, x15, x14        /* &H[5][0] */
    add     x17, x16, x14        /* &H[6][0] */
    add     x22, x17, x14        /* &H[7][0] */
    str     d16, [x15, #0]
    str d20, [x15, #8]
    str d24, [x15, #16]
    str d28, [x15, #24]
    str     d17, [x16, #0]
    str d21, [x16, #8]
    str d25, [x16, #16]
    str d29, [x16, #24]
    str     d18, [x17, #0]
    str d22, [x17, #8]
    str d26, [x17, #16]
    str d30, [x17, #24]
    str     d19, [x22, #0]
    str d23, [x22, #8]
    str d27, [x22, #16]
    str d31, [x22, #24]
    ret

/* ============================================================================
 * Lqr_frisch_newton(X_col=x0, y=x1, w_cap=x2, t_act=x3, t_stride=x4, p=x5, beta_out=x6, tau=d0)
 * Exact Mehrotra Predictor-Corrector Frisch-Newton IPM in Raw ARM64+NEON FP64
 * ============================================================================ */
.equ QR_H,       0     /* 144*8 = 1152 */
.equ QR_L,       1152  /* 144*8 = 1152 */
.equ QR_RHS_B,   2304  /* 16*8  = 128 */
.equ QR_R_P,     2432  /* 16*8  = 128 */
.equ QR_RHS,     2560  /* 16*8  = 128 */
.equ QR_DB,      2688  /* 16*8  = 128 */
.equ QR_BETA,    2816  /* 16*8  = 128 */
.equ QR_LOCAL,   2944
/* Plus saved registers frame */

Lqr_frisch_newton:
    stp     x29, x30, [sp, #-112]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     d8,  d9,  [sp, #80]
    stp     d10, d11, [sp, #96]
    mov     x29, sp
    sub     sp, sp, #QR_LOCAL

    mov     x19, x0             /* X_col */
    mov     x20, x1             /* y_vec */
    mov     x21, x2             /* w_cap */
    mov     x22, x3             /* t_act */
    mov     x23, x4             /* t_stride */
    mov     x24, x5             /* p */
    mov     x25, x6             /* beta_out */
    fmov    d8, d0              /* d8 = tau */
    ldr     d9, [x27, #C_ONE]
    fsub    d9, d9, d8          /* d9 = 1 - tau */

    /* 1. Initial OLS warm-start: XQ[j] = X[j]*w_cap, rhs_b[j]=(1-tau)*sum(XQ[j]), rhs[j]=dot(XQ[j],y) */
    ldr     x26, [x28, #CTX_XQ_COL]
    lsl     x14, x23, #3        /* col_bytes */
    lsl     x15, x22, #3        /* end_bytes */
    and     x16, x15, #~15
    mov     x7, #0              /* j */
Lqr_ols_j:
    cmp     x7, x24
    b.hs    Lqr_ols_j_done
    mul     x8, x7, x14
    add     x9, x19, x8         /* X[j] */
    add     x10, x26, x8        /* XQ[j] */
    movi    v16.2d, #0          /* sw */
    movi    v17.2d, #0          /* swy */
    mov     x11, #0
Lqr_ols_v:
    cmp     x11, x16
    b.hs    Lqr_ols_s
    ldr     q0, [x9, x11]
    ldr     q1, [x21, x11]
    ldr     q2, [x20, x11]
    fmul    v0.2d, v0.2d, v1.2d
    str     q0, [x10, x11]
    fadd    v16.2d, v16.2d, v0.2d
    fmla    v17.2d, v0.2d, v2.2d
    add     x11, x11, #16
    b       Lqr_ols_v
Lqr_ols_s:
    faddp   d16, v16.2d
    faddp   d17, v17.2d
    cmp     x11, x15
    b.hs    Lqr_ols_st
    ldr     d0, [x9, x11]
    ldr     d1, [x21, x11]
    ldr     d2, [x20, x11]
    fmul    d0, d0, d1
    str     d0, [x10, x11]
    fadd    d16, d16, d0
    fmadd   d17, d0, d2, d17
Lqr_ols_st:
    fmul    d16, d16, d9        /* (1-tau)*sum_w */
    add     x12, sp, #QR_RHS_B
    str     d16, [x12, x7, lsl #3]
    add     x12, sp, #QR_RHS
    str     d17, [x12, x7, lsl #3]
    add     x7, x7, #1
    b       Lqr_ols_j
Lqr_ols_j_done:

    /* H0 = XQ * X^T via 4x4 NEON microkernel */
    mov     x0, x26
    mov     x1, x19
    add     x2, sp, #QR_H
    mov     x3, x22
    mov     x4, x23
    mov     x5, x24
    bl      Lgram_sym_4x4

    add     x0, sp, #QR_H
    add     x1, sp, #QR_L
    mov     x2, x24
    bl      Lcholesky_factor
    cbz     x0, Lqr_fail
    add     x0, sp, #QR_L
    add     x1, sp, #QR_RHS
    add     x2, sp, #QR_BETA
    mov     x3, x24
    bl      Lcholesky_solve

    /* xb = X * beta */
    mov     x0, x19
    add     x1, sp, #QR_BETA
    ldr     x2, [x28, #CTX_XB]
    mov     x3, x22
    mov     x4, x23
    mov     x5, x24
    bl      Lgemv_X_beta

    /* Compute abs_r_sum, y_norm, and initialize d, s, z, w */
    ldr     x7, [x28, #CTX_XB]
    fmov    d0, xzr             /* abs_r_sum */
    fmov    d1, xzr             /* y_norm */
    mov     x8, #0
Lqr_init_r:
    cmp     x8, x22
    b.hs    Lqr_init_r_done
    ldr     d2, [x20, x8, lsl #3]
    ldr     d3, [x7, x8, lsl #3]
    fsub    d3, d2, d3          /* rt = y - pred */
    str     d3, [x7, x8, lsl #3]
    fabs    d3, d3
    fadd    d0, d0, d3
    fabs    d2, d2
    ldr     d4, [x21, x8, lsl #3]
    fmadd   d1, d4, d2, d1
    add     x8, x8, #1
    b       Lqr_init_r
Lqr_init_r_done:
    ldr     d5, [x27, #C_ONE]
    fmaxnm  d1, d1, d5          /* y_norm = max(1.0, y_norm) */
    scvtf   d6, x22
    fdiv    d0, d0, d6
    fmaxnm  d0, d0, d5          /* scale = max(1.0, abs_r_sum / t_act) */
    ldr     d6, [x27, #C_HALF]
    fmul    d0, d0, d6          /* 0.5 * scale */

    ldr     d10, [x27, #C_1E_13]
    fmul    d10, d10, d1        /* d10 = tol_gap = 1e-13 * y_norm */
    ldr     d11, [x27, #C_1E_11]
    fmul    d11, d11, d1
    fmul    d11, d11, d11       /* d11 = tol_res^2 = (1e-11 * y_norm)^2 */

    /* Init d, s, z, w */
    ldr     x8, [x28, #CTX_D]
    ldr     x9, [x28, #CTX_S_VEC]
    ldr     x10, [x28, #CTX_Z]
    ldr     x11, [x28, #CTX_W_VEC]
    ldr     d6, [x27, #C_ZERO]
    mov     x12, #0
Lqr_init_dszw:
    cmp     x12, x22
    b.hs    Lqr_ipm_start
    ldr     d2, [x21, x12, lsl #3] /* w_cap */
    fmul    d3, d9, d2
    str     d3, [x8, x12, lsl #3]  /* d = (1-tau)*w_cap */
    fmul    d3, d8, d2
    str     d3, [x9, x12, lsl #3]  /* s = tau*w_cap */
    ldr     d4, [x7, x12, lsl #3]  /* rt */
    fneg    d5, d4
    fmaxnm  d5, d5, d6
    fadd    d5, d5, d0
    str     d5, [x10, x12, lsl #3] /* z = max(-rt, 0) + 0.5*scale */
    fmaxnm  d4, d4, d6
    fadd    d4, d4, d0
    str     d4, [x11, x12, lsl #3] /* w = max(rt, 0) + 0.5*scale */
    add     x12, x12, #1
    b       Lqr_init_dszw

Lqr_ipm_start:
    /* Reuse x26 as iter = 0..159 (fail-closed on iteration exhaustion) */
    mov     x26, #0
Lqr_ipm_loop:
    cmp     x26, #160
    b.hs    Lqr_fail

    /* Step A: xb = X * beta (fused single-pass NEON) */
    mov     x0, x19
    add     x1, sp, #QR_BETA
    ldr     x2, [x28, #CTX_XB]
    mov     x3, x22
    mov     x4, x23
    mov     x5, x24
    bl      Lgemv_X_beta

    /* Step B: NEON residuals, gap, norm_d2, q_diag, xi */
    ldr     x7,  [x28, #CTX_XB]
    ldr     x8,  [x28, #CTX_D]
    ldr     x9,  [x28, #CTX_S_VEC]
    ldr     x10, [x28, #CTX_Z]
    ldr     x11, [x28, #CTX_W_VEC]
    ldr     x12, [x28, #CTX_R_D]
    ldr     x13, [x28, #CTX_Q_DIAG]
    ldr     x14, [x28, #CTX_XI]
    ldr     q26, [x27, #C_1E_300]
    ldr     q27, [x27, #C_1E14]
    movi    v28.2d, #0          /* vgap */
    movi    v29.2d, #0          /* vnd2 */
    mov     x0, #0
    lsl     x1, x22, #3
    and     x2, x1, #~15
Lqr_res_v:
    cmp     x0, x2
    b.hs    Lqr_res_s
    ldr     q0, [x20, x0]       /* y */
    ldr     q1, [x7, x0]        /* xb */
    ldr     q2, [x8, x0]        /* d */
    ldr     q3, [x9, x0]        /* s */
    ldr     q4, [x10, x0]       /* z */
    ldr     q5, [x11, x0]       /* w */
    fsub    v0.2d, v0.2d, v1.2d
    fsub    v0.2d, v0.2d, v5.2d
    fadd    v0.2d, v0.2d, v4.2d /* rdt = y - xb - w + z */
    str     q0, [x12, x0]
    fmla    v29.2d, v0.2d, v0.2d
    fmla    v28.2d, v2.2d, v4.2d
    fmla    v28.2d, v3.2d, v5.2d
    fmul    v6.2d, v3.2d, v4.2d
    fmla    v6.2d, v2.2d, v5.2d /* s*z + d*w */
    fmaxnm  v6.2d, v6.2d, v26.2d
    fmul    v7.2d, v2.2d, v3.2d
    fdiv    v7.2d, v7.2d, v6.2d
    fminnm  v7.2d, v7.2d, v27.2d
    str     q7, [x13, x0]       /* q_diag */
    fadd    v0.2d, v0.2d, v5.2d
    fsub    v0.2d, v0.2d, v4.2d /* xi = rdt + w - z */
    str     q0, [x14, x0]
    add     x0, x0, #16
    b       Lqr_res_v
Lqr_res_s:
    faddp   d28, v28.2d         /* d28 = gap */
    faddp   d29, v29.2d         /* d29 = norm_d2 */
    cmp     x0, x1
    b.hs    Lqr_res_done
    ldr     d0, [x20, x0]
    ldr d1, [x7, x0]
    ldr     d2, [x8, x0]
    ldr d3, [x9, x0]
    ldr     d4, [x10, x0]
    ldr d5, [x11, x0]
    fsub    d0, d0, d1
    fsub d0, d0, d5
    fadd d0, d0, d4
    str     d0, [x12, x0]
    fmadd   d29, d0, d0, d29
    fmadd   d28, d2, d4, d28
    fmadd   d28, d3, d5, d28
    fmul    d6, d3, d4
    fmadd d6, d2, d5, d6
    fmaxnm  d6, d6, d26
    fmul    d7, d2, d3
    fdiv d7, d7, d6
    fminnm d7, d7, d27
    str     d7, [x13, x0]
    fadd    d0, d0, d5
    fsub d0, d0, d4
    str     d0, [x14, x0]
Lqr_res_done:

    /* Step C: 4-column fused XQ = Q*X, r_p = rhs_b - X^T d, rhs = XQ^T xi - r_p */
    ldr     x7, [x28, #CTX_XQ_COL]
    lsl     x15, x23, #3        /* col_bytes */
    fmov    d30, xzr            /* d30 = norm_p2 */
    mov     x3, #0              /* j */
Lqr_xq_j4:
    add     x4, x3, #4
    cmp     x4, x24
    b.hi    Lqr_xq_j1
    /* Process 4 columns j..j+3 in ONE pass reading q_diag(x13), d(x8), xi(x14) ONCE! */
    mul     x5, x3, x15
    add     x6, x19, x5         /* X[j] */
    add     x9, x6, x15         /* X[j+1] */
    add     x10, x9, x15        /* X[j+2] */
    add     x11, x10, x15       /* X[j+3] */
    add     x12, x7, x5         /* XQ[j] */
    add     x16, x12, x15       /* XQ[j+1] */
    add     x17, x16, x15       /* XQ[j+2] */
    add     x0,  x17, x15       /* XQ[j+3] */

    movi    v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0 /* xtd 0..3 */
    movi    v20.2d, #0
    movi v21.2d, #0
    movi v22.2d, #0
    movi v23.2d, #0 /* rhs 0..3 */
    mov     x4, #0
Lqr_xq4_v:
    cmp     x4, x2
    b.hs    Lqr_xq4_s
    ldr     q0, [x13, x4]       /* q_diag */
    ldr     q1, [x8, x4]        /* d */
    ldr     q2, [x14, x4]       /* xi */
    ldr     q3, [x6, x4]
    ldr     q5, [x9, x4]
    ldr     q7, [x10, x4]
    ldr     q15, [x11, x4]
    fmul    v4.2d, v0.2d, v3.2d
    fmul    v6.2d, v0.2d, v5.2d
    fmul    v24.2d, v0.2d, v7.2d
    fmul    v25.2d, v0.2d, v15.2d
    str     q4, [x12, x4]
    str     q6, [x16, x4]
    str     q24, [x17, x4]
    str     q25, [x0,  x4]
    fmla    v16.2d, v3.2d, v1.2d
    fmla    v17.2d, v5.2d, v1.2d
    fmla    v18.2d, v7.2d, v1.2d
    fmla    v19.2d, v15.2d, v1.2d
    fmla    v20.2d, v4.2d, v2.2d
    fmla    v21.2d, v6.2d, v2.2d
    fmla    v22.2d, v24.2d, v2.2d
    fmla    v23.2d, v25.2d, v2.2d
    add     x4, x4, #16
    b       Lqr_xq4_v
Lqr_xq4_s:
    faddp   d16, v16.2d
    faddp d17, v17.2d
    faddp d18, v18.2d
    faddp d19, v19.2d
    faddp   d20, v20.2d
    faddp d21, v21.2d
    faddp d22, v22.2d
    faddp d23, v23.2d
    cmp     x4, x1
    b.hs    Lqr_xq4_st
    ldr     d0, [x13, x4]
    ldr d1, [x8, x4]
    ldr d2, [x14, x4]
    ldr     d3, [x6, x4]
    fmul d4, d0, d3
    str d4, [x12, x4]
    fmadd d16, d3, d1, d16
    fmadd d20, d4, d2, d20
    ldr     d3, [x9, x4]
    fmul d4, d0, d3
    str d4, [x16, x4]
    fmadd d17, d3, d1, d17
    fmadd d21, d4, d2, d21
    ldr     d3, [x10, x4]
    fmul d4, d0, d3
    str d4, [x17, x4]
    fmadd d18, d3, d1, d18
    fmadd d22, d4, d2, d22
    ldr     d3, [x11, x4]
    fmul d4, d0, d3
    str d4, [x0,  x4]
    fmadd d19, d3, d1, d19
    fmadd d23, d4, d2, d23
Lqr_xq4_st:
    add     x5, sp, #QR_RHS_B
    add     x6, sp, #QR_R_P
    add     x9, sp, #QR_RHS
    add     x5, x5, x3, lsl #3
    add     x6, x6, x3, lsl #3
    add     x9, x9, x3, lsl #3
    ldr     d0, [x5, #0]
    fsub d0, d0, d16
    str d0, [x6, #0]
    fmadd d30, d0, d0, d30
    fsub d20, d20, d0
    str d20, [x9, #0]
    ldr     d0, [x5, #8]
    fsub d0, d0, d17
    str d0, [x6, #8]
    fmadd d30, d0, d0, d30
    fsub d21, d21, d0
    str d21, [x9, #8]
    ldr     d0, [x5, #16]
    fsub d0, d0, d18
    str d0, [x6, #16]
    fmadd d30, d0, d0, d30
    fsub d22, d22, d0
    str d22, [x9, #16]
    ldr     d0, [x5, #24]
    fsub d0, d0, d19
    str d0, [x6, #24]
    fmadd d30, d0, d0, d30
    fsub d23, d23, d0
    str d23, [x9, #24]
    add     x3, x3, #4
    b       Lqr_xq_j4

Lqr_xq_j1:
    cmp     x3, x24
    b.hs    Lqr_xq_done
    mul     x5, x3, x15
    add     x6, x19, x5
    add     x12, x7, x5
    movi    v16.2d, #0
    movi    v20.2d, #0
    mov     x4, #0
Lqr_xq1_v:
    cmp     x4, x2
    b.hs    Lqr_xq1_s
    ldr     q0, [x13, x4]
    ldr     q1, [x8, x4]
    ldr     q2, [x14, x4]
    ldr     q3, [x6, x4]
    fmul    v4.2d, v0.2d, v3.2d
    str     q4, [x12, x4]
    fmla    v16.2d, v3.2d, v1.2d
    fmla    v20.2d, v4.2d, v2.2d
    add     x4, x4, #16
    b       Lqr_xq1_v
Lqr_xq1_s:
    faddp   d16, v16.2d
    faddp   d20, v20.2d
    cmp     x4, x1
    b.hs    Lqr_xq1_st
    ldr     d0, [x13, x4]
    ldr d1, [x8, x4]
    ldr d2, [x14, x4]
    ldr d3, [x6, x4]
    fmul    d4, d0, d3
    str d4, [x12, x4]
    fmadd d16, d3, d1, d16
    fmadd d20, d4, d2, d20
Lqr_xq1_st:
    add     x5, sp, #QR_RHS_B
    add     x6, sp, #QR_R_P
    add     x9, sp, #QR_RHS
    ldr     d0, [x5, x3, lsl #3]
    fsub    d0, d0, d16
    str     d0, [x6, x3, lsl #3]
    fmadd   d30, d0, d0, d30
    fsub    d20, d20, d0
    str     d20, [x9, x3, lsl #3]
    add     x3, x3, #1
    b       Lqr_xq_j1
Lqr_xq_done:

    /* Convergence test: gap < tol_gap && norm_p2 < tol_res^2 && norm_d2 < tol_res^2 */
    fcmp    d28, d10
    b.ge    Lqr_not_conv
    fcmp    d30, d11
    b.ge    Lqr_not_conv
    fcmp    d29, d11
    b.lt    Lqr_ipm_done
Lqr_not_conv:
    /* Save gap in d15 (Wait: d15 is caller-saved, store on stack or in d12? Use stack slot!) */
    /* We have unused slots at QR_RHS_B + 96 (12*8..15*8) since p <= 11! Store gap at QR_RHS_B+120 */
    add     x0, sp, #QR_RHS_B
    str     d28, [x0, #120]

    /* Step D: Weighted Gram matrix H = XQ * X^T (4x4 NEON SYRK/GEMM microkernel) */
    ldr     x0, [x28, #CTX_XQ_COL]
    mov     x1, x19
    add     x2, sp, #QR_H
    mov     x3, x22
    mov     x4, x23
    mov     x5, x24
    bl      Lgram_sym_4x4

    add     x0, sp, #QR_H
    add     x1, sp, #QR_L
    mov     x2, x24
    bl      Lcholesky_factor
    cbz     x0, Lqr_fail
    add     x0, sp, #QR_L
    add     x1, sp, #QR_RHS
    add     x2, sp, #QR_DB
    mov     x3, x24
    bl      Lcholesky_solve

    /* Step E: Affine predictor direction xdb = X * db (fused single-pass NEON) */
    mov     x0, x19
    add     x1, sp, #QR_DB
    ldr     x2, [x28, #CTX_XB]
    mov     x3, x22
    mov     x4, x23
    mov     x5, x24
    bl      Lgemv_X_beta

    /* BRANCHLESS NEON FP64 Predictor step & ap_aff / ad_aff reduction! */
    ldr     x7,  [x28, #CTX_XB]
    ldr     x8,  [x28, #CTX_D]
    ldr     x9,  [x28, #CTX_S_VEC]
    ldr     x10, [x28, #CTX_Z]
    ldr     x11, [x28, #CTX_W_VEC]
    ldr     x12, [x28, #CTX_Q_DIAG]
    ldr     x13, [x28, #CTX_XI]
    ldr     x14, [x28, #CTX_DD_AFF]
    ldr     x15, [x28, #CTX_DZ_AFF]
    ldr     x16, [x28, #CTX_DW_AFF]
    ldr     q26, [x27, #C_1E_300]
    ldr     q27, [x27, #C_ONE]
    mov     v28.16b, v27.16b    /* vap_aff = {1.0, 1.0} */
    mov     v29.16b, v27.16b    /* vad_aff = {1.0, 1.0} */
    mov     x0, #0
    lsl     x1, x22, #3
    and     x2, x1, #~15
Lqr_pred_v:
    cmp     x0, x2
    b.hs    Lqr_pred_s
    ldr     q0, [x12, x0]       /* q_diag */
    ldr     q1, [x13, x0]       /* xi */
    ldr     q2, [x7, x0]        /* xb */
    fsub    v1.2d, v1.2d, v2.2d
    fmul    v16.2d, v0.2d, v1.2d /* dd */
    str     q16, [x14, x0]
    fneg    v17.2d, v16.2d      /* ds = -dd */

    ldr     q3, [x8, x0]        /* d */
    ldr     q4, [x9, x0]        /* s */
    ldr     q5, [x10, x0]       /* z */
    ldr     q6, [x11, x0]       /* w */
    fmaxnm  v18.2d, v3.2d, v26.2d
    fmaxnm  v19.2d, v4.2d, v26.2d
    fdiv    v20.2d, v5.2d, v18.2d /* z/d */
    fdiv    v21.2d, v6.2d, v19.2d /* w/s */
    fneg    v22.2d, v5.2d
    fmls    v22.2d, v20.2d, v16.2d /* dz = -z - (z/d)*dd */
    str     q22, [x15, x0]
    fneg    v23.2d, v6.2d
    fmla    v23.2d, v21.2d, v16.2d /* dw = -w + (w/s)*dd */
    str     q23, [x16, x0]

    /* Branchless ratio tests (4 independent register chains to overlap fdiv latency!) */
    fcmlt   v0.2d, v16.2d, #0.0
    fcmlt   v2.2d, v17.2d, #0.0
    fcmlt   v7.2d, v22.2d, #0.0
    fcmlt   v24.2d, v23.2d, #0.0
    fneg    v1.2d, v3.2d
    fneg    v18.2d, v4.2d
    fneg    v19.2d, v5.2d
    fneg    v25.2d, v6.2d
    fdiv    v1.2d, v1.2d, v16.2d
    fdiv    v18.2d, v18.2d, v17.2d
    fdiv    v19.2d, v19.2d, v22.2d
    fdiv    v25.2d, v25.2d, v23.2d
    bsl     v0.16b, v1.16b, v27.16b
    bsl     v2.16b, v18.16b, v27.16b
    bsl     v7.16b, v19.16b, v27.16b
    bsl     v24.16b, v25.16b, v27.16b
    fminnm  v0.2d, v0.2d, v2.2d
    fminnm  v7.2d, v7.2d, v24.2d
    fminnm  v28.2d, v28.2d, v0.2d
    fminnm  v29.2d, v29.2d, v7.2d

    add     x0, x0, #16
    b       Lqr_pred_v
Lqr_pred_s:
    fminnmp d28, v28.2d         /* d28 = ap_aff */
    fminnmp d29, v29.2d         /* d29 = ad_aff */
    cmp     x0, x1
    b.hs    Lqr_pred_done
    ldr     d0, [x12, x0]
    ldr d1, [x13, x0]
    ldr d2, [x7, x0]
    fsub    d1, d1, d2
    fmul d16, d0, d1
    str d16, [x14, x0]
    fneg    d17, d16
    ldr     d3, [x8, x0]
    ldr d4, [x9, x0]
    ldr d5, [x10, x0]
    ldr d6, [x11, x0]
    fmaxnm  d18, d3, d26
    fmaxnm d19, d4, d26
    fdiv    d20, d5, d18
    fdiv d21, d6, d19
    fmul    d20, d20, d16
    fneg d22, d5
    fsub d22, d22, d20
    str d22, [x15, x0]
    fneg    d23, d6
    fmadd d23, d21, d16, d23
    str d23, [x16, x0]
    ldr     d7, [x27, #C_ZERO]
    fcmp    d16, d7
    b.ge Lps1
    fneg d0, d3
    fdiv d0, d0, d16
    fminnm d28, d28, d0
Lps1:
    fcmp    d17, d7
    b.ge Lps2
    fneg d0, d4
    fdiv d0, d0, d17
    fminnm d28, d28, d0
Lps2:
    fcmp    d22, d7
    b.ge Lps3
    fneg d0, d5
    fdiv d0, d0, d22
    fminnm d29, d29, d0
Lps3:
    fcmp    d23, d7
    b.ge Lqr_pred_done
    fneg d0, d6
    fdiv d0, d0, d23
    fminnm d29, d29, d0
Lqr_pred_done:

    /* Compute gap_aff in NEON */
    dup     v24.2d, v28.d[0]    /* vap */
    dup     v25.2d, v29.d[0]    /* vad */
    movi    v30.2d, #0          /* vgap_aff */
    mov     x0, #0
Lqr_gaff_v:
    cmp     x0, x2
    b.hs    Lqr_gaff_s
    ldr     q0, [x14, x0]       /* dd_aff */
    ldr     q1, [x8, x0]        /* d */
    ldr     q2, [x9, x0]        /* s */
    fmla    v1.2d, v24.2d, v0.2d
    fmls    v2.2d, v24.2d, v0.2d
    ldr     q3, [x10, x0]       /* z */
    ldr     q4, [x15, x0]       /* dz_aff */
    fmla    v3.2d, v25.2d, v4.2d
    ldr     q5, [x11, x0]       /* w */
    ldr     q6, [x16, x0]       /* dw_aff */
    fmla    v5.2d, v25.2d, v6.2d
    fmla    v30.2d, v1.2d, v3.2d
    fmla    v30.2d, v2.2d, v5.2d
    add     x0, x0, #16
    b       Lqr_gaff_v
Lqr_gaff_s:
    faddp   d30, v30.2d
    cmp     x0, x1
    b.hs    Lqr_gaff_done
    ldr     d0, [x14, x0]
    ldr     d1, [x8, x0]
    fmadd d1, d28, d0, d1
    ldr     d2, [x9, x0]
    fmul d7, d28, d0
    fsub d2, d2, d7
    ldr     d3, [x10, x0]
    ldr d4, [x15, x0]
    fmadd d3, d29, d4, d3
    ldr     d5, [x11, x0]
    ldr d6, [x16, x0]
    fmadd d5, d29, d6, d5
    fmadd   d30, d1, d3, d30
    fmadd   d30, d2, d5, d30
Lqr_gaff_done:

    /* Mehrotra centering: tau_mu = clamp((mu_aff/mu)^3, 1e-5, 0.5) * mu */
    add     x0, sp, #QR_RHS_B
    ldr     d0, [x0, #120]      /* saved gap */
    scvtf   d1, x22
    ldr     d2, [x27, #C_TWO]
    fmul    d1, d1, d2          /* 2 * t_act */
    fdiv    d2, d0, d1          /* mu = gap / (2*t_act) */
    ldr     d3, [x27, #C_ZERO]
    fmaxnm  d30, d30, d3
    fdiv    d3, d30, d1         /* mu_aff */
    ldr     d4, [x27, #C_1E_300]
    fmaxnm  d4, d2, d4
    fdiv    d3, d3, d4          /* ratio_mu */
    fmul    d4, d3, d3
    fmul    d3, d4, d3          /* sigma = ratio^3 */
    ldr     d4, [x27, #C_1E_5]
    ldr     d5, [x27, #C_HALF]
    fmaxnm  d3, d3, d4
    fminnm  d3, d3, d5
    fmul    d3, d3, d2          /* d3 = tau_mu */

    /* Step F: Compute cz, cw, xi_cor in NEON (reusing dz_aff for cz, dw_aff for cw) */
    dup     v24.2d, v3.d[0]     /* vtm */
    ldr     x17, [x28, #CTX_R_D]
    mov     x0, #0
Lqr_cor_xi_v:
    cmp     x0, x2
    b.hs    Lqr_cor_xi_s
    ldr     q0, [x8, x0]        /* d */
    ldr     q1, [x9, x0]        /* s */
    ldr     q2, [x10, x0]       /* z */
    ldr     q3, [x11, x0]       /* w */
    ldr     q4, [x14, x0]       /* dd_aff */
    ldr     q5, [x15, x0]       /* dz_aff */
    ldr     q6, [x16, x0]       /* dw_aff */
    mov     v7.16b, v24.16b
    fmls    v7.2d, v0.2d, v2.2d
    fmls    v7.2d, v4.2d, v5.2d
    fmaxnm  v0.2d, v0.2d, v26.2d
    fdiv    v7.2d, v7.2d, v0.2d /* cz */
    str     q7, [x15, x0]
    mov     v5.16b, v24.16b
    fmls    v5.2d, v1.2d, v3.2d
    fmla    v5.2d, v4.2d, v6.2d
    fmaxnm  v1.2d, v1.2d, v26.2d
    fdiv    v5.2d, v5.2d, v1.2d /* cw */
    str     q5, [x16, x0]
    ldr     q6, [x17, x0]       /* r_d */
    fsub    v6.2d, v6.2d, v5.2d
    fadd    v6.2d, v6.2d, v7.2d /* xi = r_d - cw + cz */
    str     q6, [x13, x0]
    add     x0, x0, #16
    b       Lqr_cor_xi_v
Lqr_cor_xi_s:
    cmp     x0, x1
    b.hs    Lqr_cor_xi_done
    ldr     d0, [x8, x0]
    ldr d1, [x9, x0]
    ldr d2, [x10, x0]
    ldr d4, [x11, x0]
    ldr     d5, [x14, x0]
    ldr d6, [x15, x0]
    ldr d7, [x16, x0]
    fmul    d16, d0, d2
    fsub    d16, d24, d16
    fmul    d17, d5, d6
    fsub    d16, d16, d17
    fmaxnm  d0, d0, d26
    fdiv    d16, d16, d0
    str     d16, [x15, x0]
    fmul    d17, d1, d4
    fsub    d17, d24, d17
    fmadd   d17, d5, d7, d17
    fmaxnm  d1, d1, d26
    fdiv d17, d17, d1
    str d17, [x16, x0]
    ldr     d18, [x17, x0]
    fsub d18, d18, d17
    fadd d18, d18, d16
    str d18, [x13, x0]
Lqr_cor_xi_done:

    /* Step G: Corrector RHS = XQ^T xi - r_p (4 columns at once, loading xi ONCE!) */
    ldr     x7, [x28, #CTX_XQ_COL]
    lsl     x15, x23, #3
    mov     x3, #0              /* j */
Lqr_crhs_j4:
    add     x4, x3, #4
    cmp     x4, x24
    b.hi    Lqr_crhs_j1
    mul     x5, x3, x15
    add     x6, x7, x5
    add     x9, x6, x15
    add     x10, x9, x15
    add     x11, x10, x15
    movi    v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
    mov     x4, #0
Lqr_crhs4_v:
    cmp     x4, x2
    b.hs    Lqr_crhs4_s
    ldr     q0, [x13, x4]       /* xi */
    ldr     q1, [x6, x4]
    fmla v16.2d, v1.2d, v0.2d
    ldr     q2, [x9, x4]
    fmla v17.2d, v2.2d, v0.2d
    ldr     q3, [x10, x4]
    fmla v18.2d, v3.2d, v0.2d
    ldr     q4, [x11, x4]
    fmla v19.2d, v4.2d, v0.2d
    add     x4, x4, #16
    b       Lqr_crhs4_v
Lqr_crhs4_s:
    faddp   d16, v16.2d
    faddp d17, v17.2d
    faddp d18, v18.2d
    faddp d19, v19.2d
    cmp     x4, x1
    b.hs    Lqr_crhs4_st
    ldr     d0, [x13, x4]
    ldr     d1, [x6, x4]
    fmadd d16, d1, d0, d16
    ldr     d2, [x9, x4]
    fmadd d17, d2, d0, d17
    ldr     d3, [x10, x4]
    fmadd d18, d3, d0, d18
    ldr     d4, [x11, x4]
    fmadd d19, d4, d0, d19
Lqr_crhs4_st:
    add     x5, sp, #QR_R_P
    add     x6, sp, #QR_RHS
    add     x5, x5, x3, lsl #3
    add     x6, x6, x3, lsl #3
    ldr     d0, [x5, #0]
    fsub d16, d16, d0
    str d16, [x6, #0]
    ldr     d0, [x5, #8]
    fsub d17, d17, d0
    str d17, [x6, #8]
    ldr     d0, [x5, #16]
    fsub d18, d18, d0
    str d18, [x6, #16]
    ldr     d0, [x5, #24]
    fsub d19, d19, d0
    str d19, [x6, #24]
    add     x3, x3, #4
    b       Lqr_crhs_j4
Lqr_crhs_j1:
    cmp     x3, x24
    b.hs    Lqr_crhs_done
    mul     x5, x3, x15
    add     x6, x7, x5
    movi    v16.2d, #0
    mov     x4, #0
Lqr_crhs1_v:
    cmp     x4, x2
    b.hs    Lqr_crhs1_s
    ldr     q0, [x13, x4]
    ldr     q1, [x6, x4]
    fmla    v16.2d, v1.2d, v0.2d
    add     x4, x4, #16
    b       Lqr_crhs1_v
Lqr_crhs1_s:
    faddp   d16, v16.2d
    cmp     x4, x1
    b.hs    Lqr_crhs1_st
    ldr     d0, [x13, x4]
    ldr d1, [x6, x4]
    fmadd d16, d1, d0, d16
Lqr_crhs1_st:
    add     x5, sp, #QR_R_P
    add     x6, sp, #QR_RHS
    ldr     d0, [x5, x3, lsl #3]
    fsub    d16, d16, d0
    str     d16, [x6, x3, lsl #3]
    add     x3, x3, #1
    b       Lqr_crhs_j1
Lqr_crhs_done:

    /* Reuse Cholesky factor L to solve corrector db */
    add     x0, sp, #QR_L
    add     x1, sp, #QR_RHS
    add     x2, sp, #QR_DB
    mov     x3, x24
    bl      Lcholesky_solve

    /* xdb = X * db (fused single-pass NEON) */
    mov     x0, x19
    add     x1, sp, #QR_DB
    ldr     x2, [x28, #CTX_XB]
    mov     x3, x22
    mov     x4, x23
    mov     x5, x24
    bl      Lgemv_X_beta

    /* BRANCHLESS NEON FP64 Corrector direction + ap / ad reduction */
    ldr     x7,  [x28, #CTX_XB]
    ldr     x8,  [x28, #CTX_D]
    ldr     x9,  [x28, #CTX_S_VEC]
    ldr     x10, [x28, #CTX_Z]
    ldr     x11, [x28, #CTX_W_VEC]
    ldr     x12, [x28, #CTX_Q_DIAG]
    ldr     x13, [x28, #CTX_XI]
    ldr     x14, [x28, #CTX_DD_AFF]
    ldr     x15, [x28, #CTX_DZ_AFF]
    ldr     x16, [x28, #CTX_DW_AFF]
    ldr     q26, [x27, #C_1E_300]
    ldr     q27, [x27, #C_ONE]
    mov     v28.16b, v27.16b    /* vap */
    mov     v29.16b, v27.16b    /* vad */
    mov     x0, #0
    lsl     x1, x22, #3
    and     x2, x1, #~15
Lqr_cor_v:
    cmp     x0, x2
    b.hs    Lqr_cor_s
    ldr     q0, [x12, x0]       /* q_diag */
    ldr     q1, [x13, x0]       /* xi */
    ldr     q2, [x7, x0]        /* xb */
    fsub    v1.2d, v1.2d, v2.2d
    fmul    v16.2d, v0.2d, v1.2d /* dd */
    str     q16, [x14, x0]
    fneg    v17.2d, v16.2d      /* ds = -dd */

    ldr     q3, [x8, x0]        /* d */
    ldr     q4, [x9, x0]        /* s */
    ldr     q5, [x10, x0]       /* z */
    ldr     q6, [x11, x0]       /* w */
    fmaxnm  v18.2d, v3.2d, v26.2d
    fmaxnm  v19.2d, v4.2d, v26.2d
    fdiv    v20.2d, v5.2d, v18.2d
    fdiv    v21.2d, v6.2d, v19.2d
    ldr     q22, [x15, x0]      /* cz */
    fmls    v22.2d, v20.2d, v16.2d /* dz = cz - (z/d)*dd */
    str     q22, [x15, x0]
    ldr     q23, [x16, x0]      /* cw */
    fmla    v23.2d, v21.2d, v16.2d /* dw = cw + (w/s)*dd */
    str     q23, [x16, x0]

    fcmlt   v0.2d, v16.2d, #0.0
    fcmlt   v2.2d, v17.2d, #0.0
    fcmlt   v7.2d, v22.2d, #0.0
    fcmlt   v24.2d, v23.2d, #0.0
    fneg    v1.2d, v3.2d
    fneg    v18.2d, v4.2d
    fneg    v19.2d, v5.2d
    fneg    v25.2d, v6.2d
    fdiv    v1.2d, v1.2d, v16.2d
    fdiv    v18.2d, v18.2d, v17.2d
    fdiv    v19.2d, v19.2d, v22.2d
    fdiv    v25.2d, v25.2d, v23.2d
    bsl     v0.16b, v1.16b, v27.16b
    bsl     v2.16b, v18.16b, v27.16b
    bsl     v7.16b, v19.16b, v27.16b
    bsl     v24.16b, v25.16b, v27.16b
    fminnm  v0.2d, v0.2d, v2.2d
    fminnm  v7.2d, v7.2d, v24.2d
    fminnm  v28.2d, v28.2d, v0.2d
    fminnm  v29.2d, v29.2d, v7.2d
    add     x0, x0, #16
    b       Lqr_cor_v
Lqr_cor_s:
    fminnmp d28, v28.2d
    fminnmp d29, v29.2d
    cmp     x0, x1
    b.hs    Lqr_cor_upd
    ldr     d0, [x12, x0]
    ldr d1, [x13, x0]
    ldr d2, [x7, x0]
    fsub    d1, d1, d2
    fmul d16, d0, d1
    str d16, [x14, x0]
    fneg    d17, d16
    ldr     d3, [x8, x0]
    ldr d4, [x9, x0]
    ldr d5, [x10, x0]
    ldr d6, [x11, x0]
    fmaxnm  d18, d3, d26
    fmaxnm d19, d4, d26
    fdiv    d20, d5, d18
    fdiv d21, d6, d19
    ldr     d22, [x15, x0]
    fmul d20, d20, d16
    fsub d22, d22, d20
    str d22, [x15, x0]
    ldr     d23, [x16, x0]
    fmadd d23, d21, d16, d23
    str d23, [x16, x0]
    ldr     d7, [x27, #C_ZERO]
    fcmp    d16, d7
    b.ge Lcs1
    fneg d0, d3
    fdiv d0, d0, d16
    fminnm d28, d28, d0
Lcs1:
    fcmp    d17, d7
    b.ge Lcs2
    fneg d0, d4
    fdiv d0, d0, d17
    fminnm d28, d28, d0
Lcs2:
    fcmp    d22, d7
    b.ge Lcs3
    fneg d0, d5
    fdiv d0, d0, d22
    fminnm d29, d29, d0
Lcs3:
    fcmp    d23, d7
    b.ge Lqr_cor_upd
    fneg d0, d6
    fdiv d0, d0, d23
    fminnm d29, d29, d0

Lqr_cor_upd:
    /* step_p = min(1.0, 0.99 * ap), step_d = min(1.0, 0.99 * ad) */
    ldr     d0, [x27, #C_099]
    ldr     d1, [x27, #C_ONE]
    fmul    d28, d28, d0
    fminnm d28, d28, d1
    fmul    d29, d29, d0
    fminnm d29, d29, d1
    dup     v24.2d, v28.d[0]
    dup     v25.2d, v29.d[0]

    /* Vectorized update of d, s, z, w */
    mov     x0, #0
Lqr_upd_v:
    cmp     x0, x2
    b.hs    Lqr_upd_s
    ldr     q0, [x14, x0]       /* dd */
    ldr     q1, [x8, x0]
    fmla v1.2d, v24.2d, v0.2d
    str q1, [x8, x0]
    ldr     q2, [x9, x0]
    fmls v2.2d, v24.2d, v0.2d
    str q2, [x9, x0]
    ldr     q3, [x10, x0]
    ldr q4, [x15, x0]
    fmla v3.2d, v25.2d, v4.2d
    str q3, [x10, x0]
    ldr     q5, [x11, x0]
    ldr q6, [x16, x0]
    fmla v5.2d, v25.2d, v6.2d
    str q5, [x11, x0]
    add     x0, x0, #16
    b       Lqr_upd_v
Lqr_upd_s:
    cmp     x0, x1
    b.hs    Lqr_upd_beta
    ldr     d0, [x14, x0]
    ldr     d1, [x8, x0]
    fmadd d1, d28, d0, d1
    str d1, [x8, x0]
    ldr     d2, [x9, x0]
    fmul d7, d28, d0
    fsub d2, d2, d7
    str d2, [x9, x0]
    ldr     d3, [x10, x0]
    ldr d4, [x15, x0]
    fmadd d3, d29, d4, d3
    str d3, [x10, x0]
    ldr     d5, [x11, x0]
    ldr d6, [x16, x0]
    fmadd d5, d29, d6, d5
    str d5, [x11, x0]

Lqr_upd_beta:
    add     x3, sp, #QR_BETA
    add     x4, sp, #QR_DB
    mov     x5, #0
Lqr_ub:
    cmp     x5, x24
    b.hs    Lqr_ipm_next
    ldr     d0, [x3, x5, lsl #3]
    ldr     d1, [x4, x5, lsl #3]
    fmadd   d0, d29, d1, d0
    str     d0, [x3, x5, lsl #3]
    add     x5, x5, #1
    b       Lqr_ub

Lqr_ipm_next:
    add     x26, x26, #1
    b       Lqr_ipm_loop

Lqr_ipm_done:
    add     x3, sp, #QR_BETA
    mov     x5, #0
Lqr_copy_out:
    cmp     x5, x24
    b.hs    Lqr_ok
    ldr     d0, [x3, x5, lsl #3]
    str     d0, [x25, x5, lsl #3]
    add     x5, x5, #1
    b       Lqr_copy_out
Lqr_ok:
    mov     x0, #1
    b       Lqr_ret
Lqr_fail:
    mov     x0, #0

Lqr_ret:
    mov     sp, x29
    ldp     d10, d11, [sp, #96]
    ldp     d8,  d9,  [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #112
    ret

/* ============================================================================
 * Leisenberg_noe_4x8 — 4x8 FP64 Register-Blocked Eisenberg-Noe Clearing Engine
 * 16 NEON accumulators (v16..v31) = 4 rows of Pi_T x 8 scenarios of P_cur!
 * Inner j-loop unrolled by 2 using indexed fmla.2d d[0]/d[1] (ZERO dup, ZERO spill!)
 * ============================================================================ */
.equ EN_MD,      0    /* 8 doubles = 64 */
.equ EN_ITERS,   64   /* 8 uint32  = 32 */
.equ EN_SF,      96   /* 8 doubles = 64 */
.equ EN_EL,      160  /* 8 doubles = 64 */
.equ EN_TD,      224  /* 8 doubles = 64 */
.equ EN_FD,      288  /* 8 doubles = 64 */
.equ EN_ACC,     352  /* 8 doubles = 64 */
.equ EN_LOCAL,   416

Leisenberg_noe_4x8:
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     d8,  d9,  [sp, #80]
    mov     x29, sp
    sub     sp, sp, #EN_LOCAL

    ldr     x19, [x28, #CTX_N]      /* N */
    lsl     x20, x19, #3            /* N_bytes = N * 8 */
    mov     x21, #0                 /* k = 0..K-1 */

Len_k_loop:
    ldr     x0, [x28, #CTX_K]
    cmp     x21, x0
    b.hs    Len_all_done

    /* pt = Pi_T + k*N*N*8 */
    mul     x0, x19, x19
    mul     x0, x0, x21
    ldr     x1, [x28, #CTX_PI_T]
    add     x22, x1, x0, lsl #3     /* x22 = pt */

    /* Zero bf_k[0..N-1] and compute inflow_base[i] = dot(pt[i], p_bar) */
    ldr     x0, [x28, #CTX_O_EN_BF]
    mul     x1, x21, x19
    add     x23, x0, x1, lsl #3     /* x23 = bf_k */
    ldr     x2, [x28, #CTX_INFLOW_B]
    ldr     x3, [x28, #CTX_P_BAR]
    mov     x4, #0                  /* i */
Len_ib_i:
    cmp     x4, x19
    b.hs    Len_ib_done
    str     xzr, [x23, x4, lsl #3]
    mul     x5, x4, x20
    add     x5, x22, x5
    fmov    d0, xzr
    mov     x6, #0
Len_ib_j:
    cmp     x6, x19
    b.hs    Len_ib_i_next
    ldr     d1, [x5, x6, lsl #3]
    ldr     d2, [x3, x6, lsl #3]
    fmadd   d0, d1, d2, d0
    add     x6, x6, #1
    b       Len_ib_j
Len_ib_i_next:
    str     d0, [x2, x4, lsl #3]
    add     x4, x4, #1
    b       Len_ib_i
Len_ib_done:

    /* Loop m0 = 0; m0 < M; m0 += 8 */
    mov     x24, #0                 /* x24 = m0 */
Len_m0_loop:
    ldr     x0, [x28, #CTX_M]
    cmp     x24, x0
    b.hs    Len_k_fin

    ldr     x25, [x28, #CTX_P_CUR]  /* p_cur */
    ldr     x26, [x28, #CTX_P_NXT]  /* p_nxt */
    ldr     x0,  [x28, #CTX_E_TILE]
    ldr     x1,  [x28, #CTX_P_BAR]
    ldr     x2,  [x28, #CTX_E_BASE]
    ldr     x3,  [x28, #CTX_SHOCKS]
    mul     x4, x24, x20
    add     x3, x3, x4              /* shocks[m0] */

    /* Pack 8 scenarios into p_cur[N][8] and e_tile[N][8] */
    mov     x4, #0                  /* i */
Len_pack_i:
    cmp     x4, x19
    b.hs    Len_pack_done
    ld1r    {v0.2d}, [x1]
    add     x1, x1, #8
    lsl     x5, x4, #6              /* i * 64 */
    add     x6, x25, x5
    stp     q0, q0, [x6]
    stp     q0, q0, [x6, #32]

    ldr     d1, [x2, x4, lsl #3]    /* e_base[i] */
    add     x7, x0, x5              /* e_tile[i] */
    add     x8, x3, x4, lsl #3      /* &shocks[m0][i] */
    mov     x9, #0
Len_pack_lane:
    ldr     d2, [x8]
    fsub    d2, d1, d2
    str     d2, [x7, x9, lsl #3]
    add     x8, x8, x20
    add     x9, x9, #1
    cmp     x9, #8
    b.lo    Len_pack_lane
    add     x4, x4, #1
    b       Len_pack_i
Len_pack_done:

    /* Initialize active_mask = 0xFF and iters_lane = 0 */
    add     x5, sp, #EN_ITERS
    stp     xzr, xzr, [x5]
    stp     xzr, xzr, [x5, #16]
    mov     w15, #0xFF              /* active_mask */
    mov     w14, #1                 /* it = 1..500 */

Len_iter_loop:
    cmp     w14, #500
    b.hi    Len_iter_done

    /* Zero md[0..7] on stack */
    add     x0, sp, #EN_MD
    stp     xzr, xzr, [x0]
    stp     xzr, xzr, [x0, #16]
    stp     xzr, xzr, [x0, #32]
    stp     xzr, xzr, [x0, #48]

    /* === 4x8 REGISTER-BLOCKED PICARD PASS OVER i = 0..N-4 by 4 === */
    mov     x4, #0                  /* i */
Len_i4_loop:
    add     x5, x4, #4
    cmp     x5, x19
    b.hi    Len_i1_loop

    /* Row pointers in Pi_T for i, i+1, i+2, i+3 */
    mul     x6, x4, x20
    add     x6, x22, x6             /* row0 */
    add     x7, x6, x20             /* row1 */
    add     x8, x7, x20             /* row2 */
    add     x9, x8, x20             /* row3 */

    /* Zero all 16 FP64 NEON accumulators v16..v31 */
    movi    v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
    movi    v20.2d, #0
    movi v21.2d, #0
    movi v22.2d, #0
    movi v23.2d, #0
    movi    v24.2d, #0
    movi v25.2d, #0
    movi v26.2d, #0
    movi v27.2d, #0
    movi    v28.2d, #0
    movi v29.2d, #0
    movi v30.2d, #0
    movi v31.2d, #0

    mov     x10, #0                 /* j = 0..N-1 */
    mov     x11, x25                /* P_cur + j*64 */
Len_j2_loop:
    add     x12, x10, #2
    cmp     x12, x19
    b.hi    Len_j1_tail
    /* Load 2 columns of Pi_T for all 4 rows via post-index (4 loads = 8 scalars) */
    ldr     q4, [x6], #16
    ldr     q5, [x7], #16
    ldr     q6, [x8], #16
    ldr     q7, [x9], #16
    /* Load P_cur[j, 0..7] */
    ldp     q0, q1, [x11]
    ldp     q2, q3, [x11, #32]
    /* 16 indexed-lane FP64 FMAs for column j (ZERO dup!) */
    fmla    v16.2d, v0.2d, v4.d[0]
    fmla v17.2d, v1.2d, v4.d[0]
    fmla v18.2d, v2.2d, v4.d[0]
    fmla v19.2d, v3.2d, v4.d[0]
    fmla    v20.2d, v0.2d, v5.d[0]
    fmla v21.2d, v1.2d, v5.d[0]
    fmla v22.2d, v2.2d, v5.d[0]
    fmla v23.2d, v3.2d, v5.d[0]
    fmla    v24.2d, v0.2d, v6.d[0]
    fmla v25.2d, v1.2d, v6.d[0]
    fmla v26.2d, v2.2d, v6.d[0]
    fmla v27.2d, v3.2d, v6.d[0]
    fmla    v28.2d, v0.2d, v7.d[0]
    fmla v29.2d, v1.2d, v7.d[0]
    fmla v30.2d, v2.2d, v7.d[0]
    fmla v31.2d, v3.2d, v7.d[0]
    /* Load P_cur[j+1, 0..7] */
    ldp     q0, q1, [x11, #64]
    ldp     q2, q3, [x11, #96]
    /* 16 indexed-lane FP64 FMAs for column j+1 */
    fmla    v16.2d, v0.2d, v4.d[1]
    fmla v17.2d, v1.2d, v4.d[1]
    fmla v18.2d, v2.2d, v4.d[1]
    fmla v19.2d, v3.2d, v4.d[1]
    fmla    v20.2d, v0.2d, v5.d[1]
    fmla v21.2d, v1.2d, v5.d[1]
    fmla v22.2d, v2.2d, v5.d[1]
    fmla v23.2d, v3.2d, v5.d[1]
    fmla    v24.2d, v0.2d, v6.d[1]
    fmla v25.2d, v1.2d, v6.d[1]
    fmla v26.2d, v2.2d, v6.d[1]
    fmla v27.2d, v3.2d, v6.d[1]
    fmla    v28.2d, v0.2d, v7.d[1]
    fmla v29.2d, v1.2d, v7.d[1]
    fmla v30.2d, v2.2d, v7.d[1]
    fmla v31.2d, v3.2d, v7.d[1]
    add     x10, x10, #2
    add     x11, x11, #128
    b       Len_j2_loop
Len_j1_tail:
    cmp     x10, x19
    b.hs    Len_j_done
    ldr     d4, [x6]
    ldr     d5, [x7]
    ldr     d6, [x8]
    ldr     d7, [x9]
    ldp     q0, q1, [x11]
    ldp     q2, q3, [x11, #32]
    fmla    v16.2d, v0.2d, v4.d[0]
    fmla v17.2d, v1.2d, v4.d[0]
    fmla v18.2d, v2.2d, v4.d[0]
    fmla v19.2d, v3.2d, v4.d[0]
    fmla    v20.2d, v0.2d, v5.d[0]
    fmla v21.2d, v1.2d, v5.d[0]
    fmla v22.2d, v2.2d, v5.d[0]
    fmla v23.2d, v3.2d, v5.d[0]
    fmla    v24.2d, v0.2d, v6.d[0]
    fmla v25.2d, v1.2d, v6.d[0]
    fmla v26.2d, v2.2d, v6.d[0]
    fmla v27.2d, v3.2d, v6.d[0]
    fmla    v28.2d, v0.2d, v7.d[0]
    fmla v29.2d, v1.2d, v7.d[0]
    fmla v30.2d, v2.2d, v7.d[0]
    fmla v31.2d, v3.2d, v7.d[0]
Len_j_done:
    /* Clamp all 4 rows and update max_diff in NEON */
    add     x0, sp, #EN_MD
    ldp     q12, q13, [x0]
    ldp     q14, q15, [x0, #32]
    ldr     x1, [x28, #CTX_E_TILE]
    ldr     x2, [x28, #CTX_P_BAR]
    add     x2, x2, x4, lsl #3
    lsl     x3, x4, #6
    add     x6, x1, x3              /* e_tile + i*64 */
    add     x7, x25, x3             /* p_cur + i*64 */
    add     x8, x26, x3             /* p_nxt + i*64 */
    movi    v10.2d, #0

    /* Row i+0 (v16..v19) */
    ld1r    {v11.2d}, [x2]
    ldp     q0, q1, [x6]
    ldp q2, q3, [x6, #32]
    fadd    v16.2d, v16.2d, v0.2d
    fadd v17.2d, v17.2d, v1.2d
    fadd v18.2d, v18.2d, v2.2d
    fadd v19.2d, v19.2d, v3.2d
    fmaxnm  v16.2d, v16.2d, v10.2d
    fmaxnm v17.2d, v17.2d, v10.2d
    fmaxnm v18.2d, v18.2d, v10.2d
    fmaxnm v19.2d, v19.2d, v10.2d
    fminnm  v16.2d, v16.2d, v11.2d
    fminnm v17.2d, v17.2d, v11.2d
    fminnm v18.2d, v18.2d, v11.2d
    fminnm v19.2d, v19.2d, v11.2d
    stp     q16, q17, [x8]
    stp q18, q19, [x8, #32]
    ldp     q0, q1, [x7]
    ldp q2, q3, [x7, #32]
    fsub    v0.2d, v16.2d, v0.2d
    fabs v0.2d, v0.2d
    fmaxnm v12.2d, v12.2d, v0.2d
    fsub    v1.2d, v17.2d, v1.2d
    fabs v1.2d, v1.2d
    fmaxnm v13.2d, v13.2d, v1.2d
    fsub    v2.2d, v18.2d, v2.2d
    fabs v2.2d, v2.2d
    fmaxnm v14.2d, v14.2d, v2.2d
    fsub    v3.2d, v19.2d, v3.2d
    fabs v3.2d, v3.2d
    fmaxnm v15.2d, v15.2d, v3.2d

    /* Row i+1 (v20..v23) */
    add     x2, x2, #8
    ld1r    {v11.2d}, [x2]
    ldp     q0, q1, [x6, #64]
    ldp q2, q3, [x6, #96]
    fadd    v20.2d, v20.2d, v0.2d
    fadd v21.2d, v21.2d, v1.2d
    fadd v22.2d, v22.2d, v2.2d
    fadd v23.2d, v23.2d, v3.2d
    fmaxnm  v20.2d, v20.2d, v10.2d
    fmaxnm v21.2d, v21.2d, v10.2d
    fmaxnm v22.2d, v22.2d, v10.2d
    fmaxnm v23.2d, v23.2d, v10.2d
    fminnm  v20.2d, v20.2d, v11.2d
    fminnm v21.2d, v21.2d, v11.2d
    fminnm v22.2d, v22.2d, v11.2d
    fminnm v23.2d, v23.2d, v11.2d
    stp     q20, q21, [x8, #64]
    stp q22, q23, [x8, #96]
    ldp     q0, q1, [x7, #64]
    ldp q2, q3, [x7, #96]
    fsub    v0.2d, v20.2d, v0.2d
    fabs v0.2d, v0.2d
    fmaxnm v12.2d, v12.2d, v0.2d
    fsub    v1.2d, v21.2d, v1.2d
    fabs v1.2d, v1.2d
    fmaxnm v13.2d, v13.2d, v1.2d
    fsub    v2.2d, v22.2d, v2.2d
    fabs v2.2d, v2.2d
    fmaxnm v14.2d, v14.2d, v2.2d
    fsub    v3.2d, v23.2d, v3.2d
    fabs v3.2d, v3.2d
    fmaxnm v15.2d, v15.2d, v3.2d

    /* Row i+2 (v24..v27) */
    add     x2, x2, #8
    ld1r    {v11.2d}, [x2]
    ldp     q0, q1, [x6, #128]
    ldp q2, q3, [x6, #160]
    fadd    v24.2d, v24.2d, v0.2d
    fadd v25.2d, v25.2d, v1.2d
    fadd v26.2d, v26.2d, v2.2d
    fadd v27.2d, v27.2d, v3.2d
    fmaxnm  v24.2d, v24.2d, v10.2d
    fmaxnm v25.2d, v25.2d, v10.2d
    fmaxnm v26.2d, v26.2d, v10.2d
    fmaxnm v27.2d, v27.2d, v10.2d
    fminnm  v24.2d, v24.2d, v11.2d
    fminnm v25.2d, v25.2d, v11.2d
    fminnm v26.2d, v26.2d, v11.2d
    fminnm v27.2d, v27.2d, v11.2d
    stp     q24, q25, [x8, #128]
    stp q26, q27, [x8, #160]
    ldp     q0, q1, [x7, #128]
    ldp q2, q3, [x7, #160]
    fsub    v0.2d, v24.2d, v0.2d
    fabs v0.2d, v0.2d
    fmaxnm v12.2d, v12.2d, v0.2d
    fsub    v1.2d, v25.2d, v1.2d
    fabs v1.2d, v1.2d
    fmaxnm v13.2d, v13.2d, v1.2d
    fsub    v2.2d, v26.2d, v2.2d
    fabs v2.2d, v2.2d
    fmaxnm v14.2d, v14.2d, v2.2d
    fsub    v3.2d, v27.2d, v3.2d
    fabs v3.2d, v3.2d
    fmaxnm v15.2d, v15.2d, v3.2d

    /* Row i+3 (v28..v31) */
    add     x2, x2, #8
    ld1r    {v11.2d}, [x2]
    ldp     q0, q1, [x6, #192]
    ldp q2, q3, [x6, #224]
    fadd    v28.2d, v28.2d, v0.2d
    fadd v29.2d, v29.2d, v1.2d
    fadd v30.2d, v30.2d, v2.2d
    fadd v31.2d, v31.2d, v3.2d
    fmaxnm  v28.2d, v28.2d, v10.2d
    fmaxnm v29.2d, v29.2d, v10.2d
    fmaxnm v30.2d, v30.2d, v10.2d
    fmaxnm v31.2d, v31.2d, v10.2d
    fminnm  v28.2d, v28.2d, v11.2d
    fminnm v29.2d, v29.2d, v11.2d
    fminnm v30.2d, v30.2d, v11.2d
    fminnm v31.2d, v31.2d, v11.2d
    stp     q28, q29, [x8, #192]
    stp q30, q31, [x8, #224]
    ldp     q0, q1, [x7, #192]
    ldp q2, q3, [x7, #224]
    fsub    v0.2d, v28.2d, v0.2d
    fabs v0.2d, v0.2d
    fmaxnm v12.2d, v12.2d, v0.2d
    fsub    v1.2d, v29.2d, v1.2d
    fabs v1.2d, v1.2d
    fmaxnm v13.2d, v13.2d, v1.2d
    fsub    v2.2d, v30.2d, v2.2d
    fabs v2.2d, v2.2d
    fmaxnm v14.2d, v14.2d, v2.2d
    fsub    v3.2d, v31.2d, v3.2d
    fabs v3.2d, v3.2d
    fmaxnm v15.2d, v15.2d, v3.2d

    add     x0, sp, #EN_MD
    stp     q12, q13, [x0]
    stp     q14, q15, [x0, #32]

    add     x4, x4, #4
    b       Len_i4_loop

    /* Tail rows (N % 4): 1x8 NEON */
Len_i1_loop:
    cmp     x4, x19
    b.hs    Len_rows_done
    mul     x6, x4, x20
    add     x6, x22, x6
    movi    v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
    mov     x10, #0
    mov     x11, x25
Len_t1_j:
    cmp     x10, x19
    b.hs    Len_t1_done
    ldr     d4, [x6, x10, lsl #3]
    ldp     q0, q1, [x11]
    ldp     q2, q3, [x11, #32]
    fmla    v16.2d, v0.2d, v4.d[0]
    fmla v17.2d, v1.2d, v4.d[0]
    fmla    v18.2d, v2.2d, v4.d[0]
    fmla v19.2d, v3.2d, v4.d[0]
    add     x10, x10, #1
    add     x11, x11, #64
    b       Len_t1_j
Len_t1_done:
    add     x0, sp, #EN_MD
    ldp     q12, q13, [x0]
    ldp q14, q15, [x0, #32]
    ldr     x1, [x28, #CTX_E_TILE]
    ldr     x2, [x28, #CTX_P_BAR]
    add     x2, x2, x4, lsl #3
    ld1r    {v11.2d}, [x2]
    lsl     x3, x4, #6
    add     x6, x1, x3
    add     x7, x25, x3
    add     x8, x26, x3
    movi    v10.2d, #0
    ldp     q0, q1, [x6]
    ldp q2, q3, [x6, #32]
    fadd    v16.2d, v16.2d, v0.2d
    fadd v17.2d, v17.2d, v1.2d
    fadd v18.2d, v18.2d, v2.2d
    fadd v19.2d, v19.2d, v3.2d
    fmaxnm  v16.2d, v16.2d, v10.2d
    fmaxnm v17.2d, v17.2d, v10.2d
    fmaxnm v18.2d, v18.2d, v10.2d
    fmaxnm v19.2d, v19.2d, v10.2d
    fminnm  v16.2d, v16.2d, v11.2d
    fminnm v17.2d, v17.2d, v11.2d
    fminnm v18.2d, v18.2d, v11.2d
    fminnm v19.2d, v19.2d, v11.2d
    stp     q16, q17, [x8]
    stp q18, q19, [x8, #32]
    ldp     q0, q1, [x7]
    ldp q2, q3, [x7, #32]
    fsub    v0.2d, v16.2d, v0.2d
    fabs v0.2d, v0.2d
    fmaxnm v12.2d, v12.2d, v0.2d
    fsub    v1.2d, v17.2d, v1.2d
    fabs v1.2d, v1.2d
    fmaxnm v13.2d, v13.2d, v1.2d
    fsub    v2.2d, v18.2d, v2.2d
    fabs v2.2d, v2.2d
    fmaxnm v14.2d, v14.2d, v2.2d
    fsub    v3.2d, v19.2d, v3.2d
    fabs v3.2d, v3.2d
    fmaxnm v15.2d, v15.2d, v3.2d
    stp     q12, q13, [x0]
    stp q14, q15, [x0, #32]
    add     x4, x4, #1
    b       Len_i1_loop

Len_rows_done:
    /* Swap p_cur <-> p_nxt */
    mov     x0, x25
    mov     x25, x26
    mov     x26, x0

    /* Check convergence per lane */
    add     x0, sp, #EN_MD
    add     x1, sp, #EN_ITERS
    ldr     d7, [x27, #C_1E_12]
    mov     w16, #0                 /* next_mask */
    mov     x2, #0                  /* lane */
Len_chk_lane:
    mov     w3, #1
    lsl     w3, w3, w2
    tst     w15, w3
    b.eq    Len_chk_next
    str     w14, [x1, x2, lsl #2]
    ldr     d0, [x0, x2, lsl #3]
    fcmp    d0, d7
    b.le    Len_chk_next
    orr     w16, w16, w3
Len_chk_next:
    add     x2, x2, #1
    cmp     x2, #8
    b.lo    Len_chk_lane

    mov     w15, w16
    cbz     w15, Len_iter_done
    add     w14, w14, #1
    b       Len_iter_loop
Len_iter_done:
    /* Fail closed if any of the 8 clearing lanes failed to converge within 500 rounds */
    cbnz    w15, Len_fail

    /* Summary accounting for 8 scenarios (zero sf, el, td, fd on stack) */
    add     x0, sp, #EN_SF
    mov     x1, #16
Len_zsum:
    stp     xzr, xzr, [x0], #16
    subs    x1, x1, #1
    b.ne    Len_zsum

    ldr     d8, [x27, #C_1E_9]
    ldr     d9, [x27, #C_ZERO]
    mov     x4, #0                  /* i = 0..N-1 */
Len_sum_i:
    cmp     x4, x19
    b.hs    Len_sum_store
    mul     x6, x4, x20
    add     x6, x22, x6
    movi    v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
    mov     x10, #0
    mov     x11, x25
Len_sum_j:
    cmp     x10, x19
    b.hs    Len_sum_j_done
    ldr     d4, [x6, x10, lsl #3]
    ldp     q0, q1, [x11]
    ldp     q2, q3, [x11, #32]
    fmla    v16.2d, v0.2d, v4.d[0]
    fmla v17.2d, v1.2d, v4.d[0]
    fmla    v18.2d, v2.2d, v4.d[0]
    fmla v19.2d, v3.2d, v4.d[0]
    add     x10, x10, #1
    add     x11, x11, #64
    b       Len_sum_j
Len_sum_j_done:
    add     x0, sp, #EN_ACC
    stp     q16, q17, [x0]
    stp     q18, q19, [x0, #32]

    ldr     x1, [x28, #CTX_P_BAR]
    ldr     d10, [x1, x4, lsl #3]   /* pb */
    fsub    d11, d10, d8            /* pb - 1e-9 */
    ldr     x2, [x28, #CTX_INFLOW_B]
    ldr     d12, [x2, x4, lsl #3]   /* inflow_base[i] */
    ldr     x3, [x28, #CTX_E_BASE]
    ldr     d13, [x3, x4, lsl #3]   /* e_base[i] */
    fadd    d13, d12, d13
    fsub    d13, d13, d10           /* eq0 = inflow_base + e_base - pb */
    ldr     d14, [x27, #C_ONE]

    lsl     x5, x4, #6
    add     x6, x25, x5             /* p_cur[i] */
    ldr     x7, [x28, #CTX_E_TILE]
    add     x7, x7, x5              /* e_tile[i] */
    ldr     d15, [x23, x4, lsl #3]  /* bf_k[i] */

    mov     x8, #0                  /* lane = 0..7 */
Len_sum_lane:
    ldr     d0, [x6, x8, lsl #3]    /* ps */
    ldr     d1, [x7, x8, lsl #3]    /* ev */
    ldr     d2, [x0, x8, lsl #3]    /* acc[lane] */

    /* sf[lane] += pb - ps */
    add     x9, sp, #EN_SF
    ldr     d3, [x9, x8, lsl #3]
    fsub    d4, d10, d0
    fadd    d3, d3, d4
    str     d3, [x9, x8, lsl #3]

    /* eq_post = max(0, acc + ev - pb); loss = max(0, eq0 - eq_post) */
    fadd    d4, d2, d1
    fsub    d4, d4, d10
    fmaxnm  d4, d4, d9
    fsub    d4, d13, d4
    fmaxnm  d4, d4, d9
    add     x9, sp, #EN_EL
    ldr     d3, [x9, x8, lsl #3]
    fadd    d3, d3, d4
    str     d3, [x9, x8, lsl #3]

    /* if ps < pb - 1e-9: td++ and bf_k[i]++ */
    fcmp    d0, d11
    b.ge    Len_not_td
    add     x9, sp, #EN_TD
    ldr     d3, [x9, x8, lsl #3]
    fadd    d3, d3, d14
    str     d3, [x9, x8, lsl #3]
    fadd    d15, d15, d14
Len_not_td:
    /* if inflow_base + ev < pb - 1e-9: fd++ */
    fadd    d4, d12, d1
    fcmp    d4, d11
    b.ge    Len_not_fd
    add     x9, sp, #EN_FD
    ldr     d3, [x9, x8, lsl #3]
    fadd    d3, d3, d14
    str     d3, [x9, x8, lsl #3]
Len_not_fd:
    add     x8, x8, #1
    cmp     x8, #8
    b.lo    Len_sum_lane
    str     d15, [x23, x4, lsl #3]
    add     x4, x4, #1
    b       Len_sum_i

Len_sum_store:
    ldr     x0, [x28, #CTX_M]
    mul     x1, x21, x0
    add     x1, x1, x24             /* k*M + m0 */
    lsl     x1, x1, #3
    ldr     x2, [x28, #CTX_O_EN_SF]
    add x2, x2, x1
    ldr     x3, [x28, #CTX_O_EN_EL]
    add x3, x3, x1
    ldr     x4, [x28, #CTX_O_EN_TD]
    add x4, x4, x1
    ldr     x5, [x28, #CTX_O_EN_CD]
    add x5, x5, x1
    ldr     x6, [x28, #CTX_O_EN_RD]
    add x6, x6, x1

    add     x7, sp, #EN_SF
    add     x8, sp, #EN_EL
    add     x9, sp, #EN_TD
    add     x10, sp, #EN_FD
    add     x11, sp, #EN_ITERS
    ldr     d9, [x27, #C_ZERO]
    mov     x12, #0
Len_st_lane:
    ldr     d0, [x7, x12, lsl #3]
    str d0, [x2, x12, lsl #3]
    ldr     d0, [x8, x12, lsl #3]
    str d0, [x3, x12, lsl #3]
    ldr     d1, [x9, x12, lsl #3]
    str d1, [x4, x12, lsl #3]
    ldr     d2, [x10, x12, lsl #3]
    fsub    d1, d1, d2
    fmaxnm  d1, d1, d9
    str     d1, [x5, x12, lsl #3]
    ldr     w13, [x11, x12, lsl #2]
    ucvtf   d3, w13
    str     d3, [x6, x12, lsl #3]
    add     x12, x12, #1
    cmp     x12, #8
    b.lo    Len_st_lane

    add     x24, x24, #8
    b       Len_m0_loop

Len_k_fin:
    /* Normalize bf_k[0..N-1] by 1/M */
    ldr     x0, [x28, #CTX_M]
    scvtf   d1, x0
    ldr     d2, [x27, #C_ONE]
    fdiv    d1, d2, d1
    mov     x4, #0
Len_bf_norm:
    cmp     x4, x19
    b.hs    Len_k_next
    ldr     d0, [x23, x4, lsl #3]
    fmul    d0, d0, d1
    str     d0, [x23, x4, lsl #3]
    add     x4, x4, #1
    b       Len_bf_norm

Len_k_next:
    add     x21, x21, #1
    b       Len_k_loop

Len_all_done:
    mov     x0, #1
    b       Len_ret
Len_fail:
    mov     x0, #0
Len_ret:
    mov     sp, x29
    ldp     d8,  d9,  [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

/* ============================================================================
 * __TEXT,__const — Read-only 16-byte aligned FP64 constants & magic tags
 * Completely separate from __TEXT,__text so objdump -d has ZERO data/udf!
 * ============================================================================ */
.section __TEXT,__const
.p2align 4
.globl _const_table
_const_table:
    /* #0: C_ZERO */      .double 0.0, 0.0
    /* #16: C_ONE */      .double 1.0, 1.0
    /* #32: C_HALF */     .double 0.5, 0.5
    /* #48: C_099 */      .double 0.99, 0.99
    /* #64: C_1E_300 */   .double 1.0e-300, 1.0e-300
    /* #80: C_1E14 */     .double 1.0e14, 1.0e14
    /* #96: C_1E_14 */    .double 1.0e-14, 1.0e-14
    /* #112: C_1E_13 */   .double 1.0e-13, 1.0e-13
    /* #128: C_1E_11 */   .double 1.0e-11, 1.0e-11
    /* #144: C_1E_5 */    .double 1.0e-5, 1.0e-5
    /* #160: C_100 */     .double 100.0, 100.0
    /* #176: C_1E_12 */   .double 1.0e-12, 1.0e-12
    /* #192: C_1E_9 */    .double 1.0e-9, 1.0e-9
    /* #208: C_1E_6 */    .double 1.0e-6, 1.0e-6
    /* #224: C_TWO */     .double 2.0, 2.0
    /* #240: C_INV_LN2 */ .double 1.44269504088896340736, 0.0
    /* #256: C_LN2_HI */  .double 6.93147180369123816490e-01, 0.0
    /* #272: C_LN2_LO */  .double 1.90821492927058770002e-10, 0.0
    /* #288: C_EXP_HI */  .double 709.782712893384, 0.0
    /* #304: C_EXP_LO */  .double -745.1332191019412, 0.0
    /* #320: C_2P54 */    .double 18014398509481984.0, 0.0
    /* #336: C_SQRT2 */   .double 1.4142135623730951, 0.0
    /* #352: C_EXP_POLY (1/2! .. 1/11!) */
    .double 0.5
    .double 0.16666666666666666667
    .double 0.04166666666666666667
    .double 0.00833333333333333333
    .double 0.00138888888888888889
    .double 0.00019841269841269841
    .double 0.00002480158730158730
    .double 0.00000275573192239859
    .double 0.00000027557319223986
    .double 0.00000002505210838544
    /* #432: C_LOG_POLY (1/3 .. 1/15) */
    .double 0.33333333333333333333
    .double 0.2
    .double 0.14285714285714285714
    .double 0.11111111111111111111
    .double 0.09090909090909090909
    .double 0.07692307692307692308
    .double 0.06666666666666666667
    .double 0.0  /* pad to #496 */
    /* #496: C_IN_MAGIC */  .ascii "COVR0001"
    /* #504: C_OUT_MAGIC */ .ascii "COVO0001"
    /* #512: C_INF_MASK */  .quad 0x7FF0000000000000
    /* #520: C_QNAN */      .quad 0x7FF8000000000000
