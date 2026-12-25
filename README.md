# covar-silicon

![covar-silicon header](assets/header.jpg)

**Systemic Risk, Tail Spillover, and Interbank Clearing on Raw Apple Silicon ARM64+NEON** — a standalone `16,752 B` zero-dependency macOS ARM64 Mach-O binary (zero `libc`, zero `libm`, zero dynamic libraries) implementing:

1. **Adrian-Brunnermeier (2016) Quantile-Regression $\text{CoVaR}$ & $\Delta\text{CoVaR}$ ($\tau = 0.05$ and $\tau = 0.01$)** with 7 Adrian-Brunnermeier-style lagged macro state variables $M_{t-1}$ via exact Mehrotra Predictor-Corrector Frisch-Newton Interior-Point LP (fail-closed `160`-iteration cap, unregularized-first Cholesky) and $B = 1{,}000$ circular block-bootstrap ($L = 13$ weeks) confidence intervals for the 5% tail ($\tau = 0.05$) across all four US financial sectors (`Banks`, `Insur`, `RlEst`, `Fin`).
2. **Acharya-Engle-Richardson $\text{SRISK}$ Capital Shortfall Proxy** ($k = 8\%$ prudential ratio, $d = 40\%$ crisis decline, $\text{LRMES}_i = 1 - \exp(\beta_i \ln(1-d))$) for the Top-50 active FDIC-insured US banks (`ACTIVE:1 AND INSFDIC:1`, Q3 2026 Call Reports `REPDTE:20260930`), with sector beta calibrated strictly through Q3 2026 (`<= 2026-09-25`, zero October return leakage).
3. **Eisenberg-Noe (2001) Interbank Clearing Fixed-Point & RAS Bilateral Sensitivity** across `30,000` clearing solves (`10,000` stylized synthetic stress shock scenarios $\times$ `3` RAS network topologies: Dense MaxEnt `100.0%`, Medium Density `64.5%`, and Sparse Core-Periphery `26.3%`, fail-closed `500`-round Picard cap) over the `$1.66T` Top-50 US wholesale obligations pool.

---

## Primary Public Data Sources vs. Stylized Stress Grid

All 12 raw empirical datasets and the canonical processed input (`data/processed/covar_input.bin`) are 100% public (no API keys, zero mock market/bank data) and SHA-256 pinned in [`data/manifest.json`](data/manifest.json), verified fail-closed in read-only mode by `python3 scripts/fetch_data.py --verify`:

- **Kenneth French Data Library**: Value-weighted daily 49 Industry Portfolios (`Banks`, `Insur`, `RlEst`, `Fin`) and daily Fama-French Factors (`Mkt-RF`, `RF`), compounded into **1,919 weekly observations (`1990-01-19` to `2026-10-30`)** spanning the 1998 LTCM crisis, 2008 Global Financial Crisis, March 2020 COVID shock, and March 2023 Silicon Valley Bank (SVB) regional banking turmoil. Note: the week of `2001-09-10` (1 trading day due to the 9/11 market closure) is excluded by the `>= 3` trading-day weekly filter, so `2001-09-21` conditions on `2001-09-07` lagged state variables across a 14-day gap.
- **FRED (Federal Reserve Bank of St. Louis) — Adrian-Brunnermeier-Style State Variables**: Continuous lagged macro state variables $M_{t-1}$ (`VIXCLS`, `DFF - DTB3`, $\Delta\text{DTB3}$, `T10Y3M`, `BAA10Y`, lagged weekly market return, and Real Estate excess return `RlEst - Mkt`), with `TEDRATE`, `SOFR`, `DGS10`, and `SP500` also pinned. Compared to the canonical Adrian & Brunnermeier (2016) specification, this panel uses VIX (`VIXCLS`) instead of rolling realized equity volatility, `DFF - DTB3` instead of the discontinued TED spread (ended Jan 2022), and *levels* of `T10Y3M` and `BAA10Y` instead of weekly changes.
- **FDIC BankFind Financials API (`ACTIVE:1 AND INSFDIC:1`)**: Strictly active FDIC-insured US commercial banks and savings institutions as of Q3 2026 (`REPDTE:20260930`; Top-50 snapshot representing **$20.74T** in assets, **$1.91T** in book equity, and **$1.66T** in Tier 1 capital).
- **Stylized Synthetic Stress Shock Grid (Eisenberg-Noe Input)**: While all 50 bank balance sheets and wholesale marginals are real FDIC Q3 2026 Call Report figures, the `10,000` Eisenberg-Noe shock scenarios are **stylized synthetic stress scenarios** generated deterministically (seed `20261224`): `500` single-bank idiosyncratic sweeps (Regime A), `1,000` systemic macro haircuts (`4%–14%`) plus targeted triple shocks among the top-15 banks (Regime B), and `8,500` one-factor Student-$t(\text{df}=4)$ correlated asset-loss draws (Regime C). Clearing shortfalls and contagion rates therefore reflect this stress-test grid rather than empirical interbank loss realizations.

> **Interbank Pool Scope, Scaling & Negative $e_{\text{base}}$ Disclosure:** US Call Reports publish bank-level wholesale marginals (`FREPO + CHBAL` = `$2,931.12B` raw claims; `FREPP + OTHBRF` = `$1,657.39B` wholesale obligations) rather than bilateral bank-to-bank exposures $L_{ij}$. Per FFIEC Call Report instructions, `CHBAL` and `OTHBRF` include exposures outside the modeled Top-50 banking network (such as Federal Reserve balances and Federal Home Loan Bank advances). To close the Top-50 clearing pool (`$1,657.39B`), we preserve each bank's nominal obligation $\bar{p}_i = \text{FREPP}_i + \text{OTHBRF}_i$ and scale raw claims by `0.565` (`1,657.39 / 2,931.12`) before reconstructing $L_{ij}$ via RAS Iterative Proportional Fitting (relative marginal error `< 7e-14`) across three explicit density topologies (`100.0%`, `64.5%`, `26.3%`). Under this closure ($e_{\text{base}} = \text{Tier1} + \bar{p} - c$), three custody/trust charters begin with negative pre-shock external cash flow $e_{\text{base}}$ (`BANK OF NEW YORK MELLON -$49.79B`, `STATE STREET BANK&TRUST CO -$48.41B`, `NORTHERN TRUST CO -$3.06B`), departing from the non-negative external cash-flow assumption of Eisenberg & Noe (2001).

---

## Empirical Systemic Risk & Hardware Benchmark Results

![covar-silicon 4-panel empirical and benchmark figure](assets/covar_benchmark.png)

### 1. Adrian-Brunnermeier-Style $\Delta\text{CoVaR}$ Across US Financial Sectors (`1990–2026`, $T=1{,}919$, $B=1{,}000$ at $\tau=0.05$)

| Sector | $\hat{\beta}_{0.05}^{\text{sys}\|i}$ (Boot SE) | Mean $\text{VaR}_{0.05}$ | Mean $\Delta\text{CoVaR}_{0.05}$ [95% Boot CI] | GFC Peak (Oct 2008) | COVID Peak (Mar 2020) | SVB Stress (Mar 2023) | Worst $\Delta\text{CoVaR}_{0.01}$ (Date) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Banks** | `0.7893` (`0.0250`) | `-4.81%` | **`-4.11%`** `[-4.54%, -3.67%]` | **`-19.46%`** (`2008-10-31`) | **`-17.27%`** (`2020-03-27`) | **`-6.77%`** (`2023-03-24`) | **`-25.40%`** (`2008-10-31`) |
| **Insur** | `0.9067` (`0.0255`) | `-3.96%` | **`-3.90%`** `[-4.22%, -3.51%]` | `-17.77%` (`2008-10-31`) | `-16.01%` (`2020-03-27`) | `-6.64%` (`2023-03-24`) | `-26.36%` (`2008-10-31`) |
| **RlEst** | `0.6910` (`0.0215`) | `-5.32%` | **`-3.83%`** `[-4.12%, -3.34%]` | `-17.37%` (`2008-10-31`) | `-15.84%` (`2020-03-27`) | `-6.90%` (`2023-03-17`) | `-29.13%` (`2008-10-31`) |
| **Fin** | `0.7271` (`0.0383`) | `-4.90%` | **`-3.84%`** `[-4.37%, -3.40%]` | `-15.05%` (`2008-10-31`) | `-14.43%` (`2020-03-27`) | `-6.07%` (`2023-03-17`) | `-24.42%` (`2020-03-27`) |

- Average weekly 5% $\Delta\text{CoVaR}$ point estimates span **`-4.11%`** (`Banks`) to **`-3.83%`** (`RlEst`), with **overlapping 95% block-bootstrap confidence intervals across all four sectors** (`Banks` `[-4.54%, -3.67%]` vs. `Insur` `[-4.22%, -3.51%]`, `Fin` `[-4.37%, -3.40%]`, `RlEst` `[-4.12%, -3.34%]`), so cross-sector mean differences are not statistically significant.
- Because the 4-sector financial system proxy $X_t^{\text{sys}}$ is an equal-weighted average of the four sectors, each sector mechanically comprises `25%` of $X_t^{\text{sys}}$. Bootstrap inference ($B = 1{,}000$, $L = 13$ weeks) is computed for the 5% tail ($\tau = 0.05$); 1% figures are point estimates.
- Banking 5% $\Delta\text{CoVaR}$ peaks at **`-19.46%`** on `2008-10-31` and **`-17.27%`** on `2020-03-27`, while `Fin` records its deepest 1% point estimate during the March 2020 dash-for-cash (`-24.42%` on `2020-03-27`).

### 2. Balance-Sheet SRISK Capital Shortfall (FDIC Top-50 Active Insured US Banks, Q3 2026)

Under $k = 8\%$ prudential leverage, $d = 40\%$ six-month crisis decline, and strict Q3 2026 beta calibration (`<= 2026-09-25`, `1,914` weekly observations, empirical US Banks sector $\beta = 1.1999$), aggregate Top-50 SRISK totals **`$567.35B`** across **41 of 50** insured charters (including SoFi Bank NA; top 5 charters account for `$387.66B`, or `68.3%` of total shortfall):

| Rank | Insured Charter (`ACTIVE:1 AND INSFDIC:1`) | FDIC Cert | Assets ($B) | Equity ($B) | Tier 1 ($B) | LRMES | SRISK ($B) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | JPMORGAN CHASE BANK NA | `628` | `4,174.63` | `331.61` | `296.41` | `48.29%` | **`149.68`** |
| 2 | BANK OF AMERICA NA | `3510` | `2,657.39` | `236.56` | `183.95` | `46.37%` | **`76.94`** |
| 3 | CITIBANK NATIONAL ASSN | `7213` | `2,018.87` | `169.83` | `153.68` | `47.32%` | **`65.61`** |
| 4 | WELLS FARGO BANK NA | `3511` | `1,914.65` | `161.36` | `143.44` | `47.29%` | **`62.01`** |
| 5 | GOLDMAN SACHS BANK USA | `33124` | `789.72` | `55.49` | `54.54` | `50.40%` | **`33.42`** |
| 6 | STATE STREET BANK&TRUST CO | `14` | `397.45` | `28.80` | `20.32` | `49.87%` | **`16.21`** |
| 7 | BANK OF NEW YORK MELLON | `639` | `392.89` | `28.51` | `21.59` | `49.84%` | **`15.99`** |

### 3. Eisenberg-Noe (2001) Interbank Clearing & RAS Topology Sensitivity (`30,000` Solves, Stylized Stress Grid)

| RAS Topology | Active Links (Density) | Mean Row HHI | RAS Marginal Error | Mean Total Defaults | Mean Contagion Defaults ($\ge 2$ rd) | Scenarios w/ Contagion | Mean Shortfall ($B) | 99th Pct Shortfall ($B) | Mean (Max) Picard Rounds |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense MaxEnt RAS** | `2,450` (`100.0%`) | `0.1674` | `4.95e-14` | `4.195` | `1.064` | `12.17%` (`1,217`) | `$114.68B` | `$1,609.09B` | `6.82` (`206`) |
| **Medium Density RAS** | `1,580` (`64.5%`) | `0.1840` | `6.95e-14` | `4.217` | `1.086` | `12.14%` (`1,214`) | `$114.61B` | `$1,609.39B` | `6.73` (`195`) |
| **Sparse Core-Periphery RAS** | `644` (`26.3%`) | `0.2600` | `4.71e-14` | `4.214` | `1.083` | `12.01%` (`1,201`) | `$113.64B` | `$1,610.35B` | `6.50` (`223`) |

- All `30,000` scenarios converge cleanly to `< 1e-12` within the `500`-round Picard cap (maximum `206` dense, `195` medium, `223` sparse; zero unconverged scenarios).
- Contagion is heavily driven by the targeted stress grid: Regime B (macro haircut + targeted top-15 triple shock) generates **`926` of `1,217`** contagion events in the dense topology (`924/1,214` medium, `917/1,201` sparse).
- Under this stress grid and `0.565` claims-scaling closure, the three charters with negative pre-shock $e_{\text{base}}$ show the highest scenario default frequencies (`STATE STREET BANK&TRUST CO` `14.0%`, `BANK OF NEW YORK MELLON` `13.2%`, `NORTHERN TRUST CO` `11.4%`).

---

## Native Apple Silicon Performance (`Apple M5 Max`, `CNTVCT_EL0`)

All three binaries execute the **exact same algorithm, tolerances, convergence caps (`160` QR / `500` EN), pre-touched `MAP_PRIVATE|MAP_ANON` buffers, and register-blocked microkernels** (4×4 SYRK/GEMM Gram, fused single-pass GEMV, 4-column `XQ`/`r_p`/`rhs` + branchless NEON step-length reductions, and 4×8 clearing kernel with `j+2` unrolling and indexed-lane FMAs). Timings are the median of **6 interleaved cyclic-rotation trials** (+1 untimed warmup per engine) measured with the ARM64 fixed-rate architectural counter (`CNTVCT_EL0 / CNTFRQ_EL0`, **not** a CPU core cycle counter) and cross-checked against Python `time.perf_counter()` wall-clock time (strictly from [`results/benchmark_receipts.json`](results/benchmark_receipts.json)):

| Engine | Compiler / Flags | Binary Size | Compute (ms, `CNTVCT_EL0`) | Wall-Clock (ms, `perf_counter`) | QR + 1,000x Boot (ms) | SRISK + 30k Clearing (ms) | vs Scalar C | vs Matched NEON-C |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dist/covar_c`** | `clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize` | `50,728 B` (`49.5 KB`) | `14,354.71` | `14,361.20` | `14,206.65` | `148.49` | `1.00x` | `0.18x` |
| **`dist/covar_c_simd`** | `clang -O3 -mcpu=native` (matched `<arm_neon.h>` + `restrict`, strict IEEE-754) | `50,800 B` (`49.6 KB`) | `2,549.41` | `2,555.31` | `2,480.51` | `68.98` | `5.63x` | `1.00x` |
| **`dist/covar_arm64`** | Raw ARM64+NEON (`0` dylibs, `728` NEON: `532` arith + `196` Q-ld/st) | **`16,752 B`** (`16.4 KB`) | **`2,538.36`** | **`2,543.97`** | **`2,465.91`** | **`72.28`** | **`5.66x`** | **`1.00x`** (`1.004x`) |

> **Timer Frequency Note (`CNTFRQ_EL0`):** On macOS 15+/26 Apple Silicon, XNU exposes `CNTFRQ_EL0 = 1 GHz` (`1,000,000,000 Hz`) to binaries linked against macOS 15+ SDK (`covar_c`, `covar_c_simd`) and `24 MHz` (`24,000,000 Hz`) to standalone binaries targeting macOS 14.0 `LC_BUILD_VERSION` (`covar_arm64`). Each engine divides its `CNTVCT_EL0` ticks by its own `CNTFRQ_EL0`; wall-clock `perf_counter()` independently confirms all three timings within `~6 ms` of process startup/I/O overhead.

### What the Matched-Kernel Benchmark Actually Shows
- **Microkernel design vs. raw assembly:** Porting the exact same 4×4 blocked Gram, fused single-pass GEMV, 4-column `XQ`/`r_p`/`rhs` + branchless NEON step-length reductions, and 4×8 clearing kernel into `<arm_neon.h>` intrinsics with `restrict` brings `dist/covar_c_simd` into **exact performance parity (`1.00x`, `0.44%` delta)** with hand-written raw ARM64 assembly (`2,549.41 ms` vs. `2,538.36 ms`), while both deliver **`5.63x–5.66x`** speedup over scalar `-O3` C (`14,354.71 ms`).
- **What raw ARM64+NEON still wins:** Zero dynamic library dependencies (`nm -u` empty, `otool -L` empty, direct Darwin `SVC #0x80` syscalls), **`3.0x` smaller executable** (`16,752 B` vs. `50,800 B`), complete deterministic instruction-level control (`3,403` pure instructions, `728` NEON instructions: `532` `.2d`/`.16b` vector compute + `196` 128-bit `Q` load/store), and zero compiler codegen drift.

### Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

| Field | Value |
| :--- | :--- |
| **`arm64_ms`** | `2,538.358 ms` (`CNTVCT_EL0` median of 6 interleaved cyclic trials + 1 warmup; `qr=2,465.906 ms`, `srisk+en=72.283 ms`; `wall=2,543.973 ms`) |
| **`fair_c_ms`** | `2,549.414 ms` (`clang -O3 -mcpu=native`, strict IEEE-754 matched `<arm_neon.h>` + `restrict`; `qr=2,480.508 ms`, `srisk+en=68.976 ms`; scalar C: `14,354.707 ms`) |
| **`live_ratio`** | **`1.004x`** (`fair_c_ms / arm64_ms = 2,549.414 / 2,538.358 = 1.0044x`; `5.655x` vs. scalar `-O3` C) |
| **`prior_ratio`** | `0.998x` (`2,400.627 / 2,404.972 ms`, Dec 24, 2026 Apple M5 Max) |
| **`handicap_fixed`** | Symmetric: (a) ARM64 (`src/covar_arm64.s`) converted all hot 2-branch loops to 1-branch bottom-tested loops and held Eisenberg-Noe `md0..md3` in NEON registers `v12..v15` (0 `eor.16b` stalls, `movi.2d #0` throughout); (b) C-SIMD (`src/covar_c_simd.c`, `src/covar_common.h`) added missing `restrict` qualifiers across all hot pointers |
| **`c_ffast_math_check`** | `PASS` — zero `-ffast-math` flags across all build scripts (`clang -O3 -mcpu=native`, strict IEEE-754 FP64) |
| **`verdict`** | **TIE (`1.004x` vs. matched strict-IEEE-754 NEON-C; `5.66x` vs. scalar C)** — bit-exact `0.000e+00` vs. prior ARM64 payload, `7.11e-14` coefs / `0.0` EN shortfall vs. NEON-C, `5.369e-10` vs. HiGHS LP, `scripts/verify.sh` 100% PASS |

---

## Numerical Verification & Hardening

- **100% True LP Convergence (Zero Iteration Exhaustion)**: With unregularized-first Cholesky (`reg = 0` on attempt 0, adaptive fallback on failure) and fail-closed iteration caps (`160` QR / `500` EN), **all `20` full-sample QR fits, all `12,000` bootstrap QR fits, and all `30,000` Eisenberg-Noe clearing scenarios converge cleanly**.
  - Max coefficient difference across all 20 full-sample QR fits vs. `scipy.optimize.linprog(method="highs")` is **`5.369e-10`** (check-loss strictly below `statsmodels.QuantReg` IRLS).
  - Previously unconverged bootstrap draws (e.g., `Fin` draw 28) now match exact weighted HiGHS LP to **`7.60e-11`** ($\beta_{\text{sys}}$) and **`3.98e-10`** ($\Delta\text{CoVaR}$).
- **Live Fresh Cross-Engine Parity**: Running all 3 shipped binaries fresh in isolation verifies agreement across all `189,122` float64 outputs: `dist/covar_arm64` matches `dist/covar_c_simd` to `7.11e-14` on all 20 point-estimate QR vectors, `2.84e-14` on all 30,704 weekly series points, `6.19e-12` on all 4,000 bootstrap $\Delta\text{CoVaR}$ draws (`6.00e-14` on $\beta_{\text{sys}}$), `1.46e-11` on SRISK, and **`0.0` (bit-exact)** on all 30,000 Eisenberg-Noe clearing shortfalls & default counts (`5.34e-11` max diff vs. Scalar-C across all 4,000 bootstrap draws).
- **Subnormal Math Probe (`flags == 1`)**: Directly verified subnormal `exp` (`-720.0 -> 2.032e-313`, max rel err `1.19e-15`) and subnormal `log` (`5e-324 -> -744.4401`, max rel err `0.0`).
- **Hardening Controls**: Deferred output `open(O_WRONLY|O_CREAT)` (no `O_TRUNC`) strictly AFTER full input validation (so invalid inputs leave zero empty output files); TOCTOU-free `fstat64` `(st_dev, st_ino)` aliasing guard before `ftruncate`; checked `SYS_CLOSE` on both input and output descriptors; private `MAP_PRIVATE|MAP_ANON` input read copy; IEEE-754 `0x7FF` input & output finiteness checks; dynamically audited `objdump -d` (`0` `x18`, `0` `udf`/`<unknown>`, `0` SP/XZR misuse); exact deterministic exit codes `2..17` (live OS/filesystem tests across all 3 binaries for `0, 2, 3, 4, 7, 8, 9, 10, 11, 13, 14, 15, 16`; DYLD syscall-fault interposition on C/NEON-C for `5, 6, 12, 17` + ARM64 exit-stub verification).

---

## Scope, Limitations & Where We Lose

- **Charter-Level vs. Holding-Company SRISK Proxy**: FDIC Call Reports cover bank subsidiaries (`ACTIVE:1 AND INSFDIC:1`) with book equity (`EQTOT`) rather than publicly traded Bank Holding Company (BHC) market capitalization. Our SRISK uses a leverage-modulated sector-beta balance-sheet proxy calibrated strictly through Q3 2026 (`<= 2026-09-25`) rather than V-Lab's DCC-GJR-GARCH equity-market SRISK; non-bank broker-dealer and parent holding-company liabilities outside the insured charter are excluded.
- **RAS Bilateral Reconstruction, External Exposures & Synthetic Shocks**: Call Report `CHBAL` and `OTHBRF` include non-interbank exposures (e.g., Federal Reserve balances and FHLB advances); closing the Top-50 pool scales raw claims (`$2.931T`) by `0.565` to match `$1.657T` obligations and yields negative pre-shock $e_{\text{base}}$ for three custody banks (`BNY Mellon`, `State Street`, `Northern Trust`). Bilateral cells $L_{ij}$ are RAS reconstructions rather than confidential FR Y-15 / Fedwire exposures, and all `10,000` shock scenarios are stylized synthetic stress draws (with Regime B driving `926/1,217` dense contagion events).
- **Adrian-Brunnermeier-Style State Variables & 25% Sector Overlap**: The 7 state variables substitute VIX, `DFF - DTB3`, and term/credit spread levels for realized volatility, TED spread, and spread changes; the September 10, 2001 week is skipped across a 14-day gap; each sector mechanically accounts for `25%` of the equal-weighted 4-sector system return $X_t^{\text{sys}}$; bootstrap CIs cover the 5% tail and overlap across all four sectors.
- **Where Raw ARM64+NEON Loses**:
  1. **Portability**: `dist/covar_arm64` targets macOS Apple Silicon (`arm64-apple-darwin`) exclusively via Darwin `SVC #0x80` syscalls and will not run on Linux ARM64 or x86-64.
  2. **Raw Throughput vs. Matched NEON-C**: Once the exact same register-blocked microkernels are written in C with `<arm_neon.h>` intrinsics and `restrict`, Apple Clang `-O3 -mcpu=native` matches raw ARM64 assembly (`2,549.41 ms` vs. `2,538.36 ms`, `1.004x`) with far better portability and maintainability.
  3. **Multi-Core & High-Dimensional Scaling**: All three binaries are intentionally single-threaded (`CNTVCT_EL0` single-core throughput comparison); a multi-threaded implementation parallelizing the $B = 1{,}000$ bootstrap draws and `30,000` clearing scenarios across Apple Silicon performance cores would finish substantially faster. For arbitrary high-dimensional $P \gg 11$ quantile regressions, Apple AMX / Accelerate `dgemm` + `dpotrf` would surpass hand-written NEON.

---

## Reproducibility

```bash
# 1. Verify pinned primary raw datasets + processed input (strictly read-only, fail-closed)
python3 scripts/fetch_data.py --verify

# 2. Run strictly NON-MUTATING verification gate on shipped binaries, receipts, live parity & pytests
./scripts/verify.sh

# 3. Rebuild processed input, recompile all 3 binaries, run 6 interleaved trials & regenerate charts
./scripts/regenerate.sh
```

**Author:** Md Deluair Hossen (`deluair@users.noreply.github.com`)

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (covar-silicon):** **No for general production (`1.004×`, statistical tie vs matched NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Exact dead heat (`1.004×`, `2,538.36` vs `2,549.41 ms`) once 4×4 blocked Gram + 4×8 clearing are ported to NEON-C with `restrict`; all `5.66×` comes from algorithmic blocking + NEON, which Rust/C captures 100%. Virtually all of the speedup over scalar C (`5.66×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `16,752 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`12,020 QR IPM Regressions + SRISK + 30k Eisenberg-Noe`) | **`2,538.36 ms`** (`1.00×`) | `2,549.41 ms` (**`1.004×`**) | `14,354.71 ms` (`5.66×`) | — (Scalar-C 5.66×) |
| **Binary Footprint & Imports** | **`16,752 B`**, `728` NEON/Q ops, **`0` libc/libm imports** | `50,800 B` (`clang`/LLVM; same backend as `rustc`) | ~`34–51 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
