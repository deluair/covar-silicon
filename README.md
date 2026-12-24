# covar-silicon

![covar-silicon header](assets/header.jpg)

**Systemic Risk, Tail Spillover, and Interbank Clearing on Raw Apple Silicon ARM64+NEON** — a standalone `16,752 B` zero-dependency macOS ARM64 Mach-O binary (zero `libc`, zero `libm`, zero dynamic libraries) implementing:

1. **Adrian-Brunnermeier (2016) Quantile-Regression $\text{CoVaR}$ & $\Delta\text{CoVaR}$ ($\tau = 0.05$ and $\tau = 0.01$)** with 7 canonical lagged macro state variables $M_{t-1}$ via exact Mehrotra Predictor-Corrector Frisch-Newton Interior-Point LP and $B = 1{,}000$ circular block-bootstrap ($L = 13$ weeks) confidence intervals across all four US financial sectors (`Banks`, `Insur`, `RlEst`, `Fin`).
2. **Acharya-Engle-Richardson $\text{SRISK}$ Capital Shortfall Proxy** ($k = 8\%$ prudential ratio, $d = 40\%$ crisis decline, $\text{LRMES}_i = 1 - \exp(\beta_i \ln(1-d))$) for the Top-50 active FDIC-insured US banks (`ACTIVE:1 AND INSFDIC:1`, Q3 2026 Call Reports).
3. **Eisenberg-Noe (2001) Interbank Clearing Fixed-Point & RAS Bilateral Sensitivity** across `30,000` clearing solves (`10,000` stress shock scenarios $\times$ `3` RAS network topologies: Dense MaxEnt 100%, Medium Density 64%, and Sparse Core-Periphery 26%) over the `$1.66T` Top-50 US wholesale interbank pool.

---

## Primary Public Data Sources (Zero Mock Data)

All 12 raw inputs are 100% public (no API keys) and SHA-256 pinned in [`data/manifest.json`](data/manifest.json), verified fail-closed in read-only mode by `python3 scripts/fetch_data.py --verify`:

- **Kenneth French Data Library**: Value-weighted daily 49 Industry Portfolios (`Banks`, `Insur`, `RlEst`, `Fin`) and daily Fama-French Factors (`Mkt-RF`, `RF`), compounded into **1,919 weekly observations (`1990-01-19` to `2026-10-30`)** spanning the 1998 LTCM crisis, 2008 Global Financial Crisis, March 2020 COVID shock, and March 2023 Silicon Valley Bank (SVB) regional banking turmoil.
- **FRED (Federal Reserve Bank of St. Louis)**: Continuous lagged macro state variables $M_{t-1}$: `VIXCLS` (equity volatility), `DFF - DTB3` (short-term funding spread), $\Delta\text{DTB3}$ (3M Treasury change), `T10Y3M` (yield-curve slope), `BAA10Y` (Moody's Baa credit spread), weekly equity market return, and Real Estate excess return (`RlEst - Mkt`), with `TEDRATE`, `SOFR`, `DGS10`, and `SP500` also pinned.
- **FDIC BankFind Financials API (`ACTIVE:1 AND INSFDIC:1`)**: Strictly active FDIC-insured US commercial banks and savings institutions as of Q3 2026 (`REPDTE:20260930`, 4,214 active insured banks; Top-50 snapshot representing **$20.74T** in assets, **$1.91T** in book equity, and **$1.66T** in Tier 1 capital).

> **RAS Bilateral Exposure Disclosure:** US Call Reports publish bank-level wholesale interbank marginals (`FREPO + CHBAL` = `$2.93T` claims; `FREPP + OTHBRF` = `$1.66T` wholesale obligations, strictly positive across all 50 banks) but do not disclose bilateral bank-to-bank cells $L_{ij}$. We construct the closed-system Top-50 clearing pool (`$1,657.39B`) by preserving every bank's exact FDIC nominal obligation $\bar{p}_i = \text{FREPP}_i + \text{OTHBRF}_i$ and reconstructing bilateral cells via Bregman/RAS Iterative Proportional Fitting (relative marginal error `< 7e-14`) across three explicit density/concentration topologies (100% MaxEnt, 64% Medium, 26% Core-Periphery).

---

## Empirical Systemic Risk & Hardware Benchmark Results

![covar-silicon 4-panel empirical and benchmark figure](assets/covar_benchmark.png)

### 1. Adrian-Brunnermeier (2016) $\Delta\text{CoVaR}$ Across US Financial Sectors (`1990–2026`, $T=1{,}919$, $B=1{,}000$)

| Sector | $\hat{\beta}_{0.05}^{\text{sys}\|i}$ (Boot SE) | Mean $\text{VaR}_{0.05}$ | Mean $\Delta\text{CoVaR}_{0.05}$ [95% Boot CI] | GFC Peak (Oct 2008) | COVID Peak (Mar 2020) | SVB Stress (Mar 2023) | Worst $\Delta\text{CoVaR}_{0.01}$ (Date) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Banks** | `0.7893` (`0.0250`) | `-4.81%` | **`-4.11%`** `[-4.54%, -3.67%]` | **`-19.46%`** (`2008-10-31`) | **`-17.27%`** (`2020-03-27`) | **`-6.77%`** (`2023-03-24`) | **`-25.40%`** (`2008-10-31`) |
| **Insur** | `0.9067` (`0.0255`) | `-3.96%` | **`-3.90%`** `[-4.22%, -3.51%]` | `-17.77%` (`2008-10-31`) | `-16.01%` (`2020-03-27`) | `-6.64%` (`2023-03-24`) | `-26.36%` (`2008-10-31`) |
| **RlEst** | `0.6910` (`0.0215`) | `-5.32%` | **`-3.83%`** `[-4.12%, -3.34%]` | `-17.37%` (`2008-10-31`) | `-15.84%` (`2020-03-27`) | `-6.90%` (`2023-03-17`) | `-29.13%` (`2008-10-31`) |
| **Fin** | `0.7271` (`0.0383`) | `-4.90%` | **`-3.84%`** `[-4.37%, -3.40%]` | `-15.05%` (`2008-10-31`) | `-14.43%` (`2020-03-27`) | `-6.07%` (`2023-03-17`) | `-24.42%` (`2020-03-27`) |

- **Banks** generate the largest average weekly systemic spillover (`-4.11%` at 5%, 95% block-bootstrap CI `[-4.54%, -3.67%]`), peaking at **`-19.46%`** on `2008-10-31` and **`-17.27%`** on `2020-03-27`.
- **Trading/Brokerage (`Fin`)** registers its deepest 1% systemic tail spillover during the March 2020 dash-for-cash (`-24.42%` on `2020-03-27`).

### 2. Balance-Sheet SRISK Capital Shortfall (FDIC Top-50 Active Insured US Banks, Q3 2026)

Under $k = 8\%$ prudential leverage and $d = 40\%$ six-month crisis decline, aggregate Top-50 SRISK totals **`$566.97B`** across **40 of 50** insured charters (top 5 charters account for `$387.44B`, or `68.3%` of total shortfall):

| Rank | Insured Charter (`ACTIVE:1 AND INSFDIC:1`) | FDIC Cert | Assets ($B) | Equity ($B) | Tier 1 ($B) | LRMES | SRISK ($B) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | JPMORGAN CHASE BANK NA | `628` | `4,174.63` | `331.61` | `296.41` | `48.27%` | **`149.61`** |
| 2 | BANK OF AMERICA NA | `3510` | `2,657.39` | `236.56` | `183.95` | `46.34%` | **`76.89`** |
| 3 | CITIBANK NATIONAL ASSN | `7213` | `2,018.87` | `169.83` | `153.68` | `47.29%` | **`65.57`** |
| 4 | WELLS FARGO BANK NA | `3511` | `1,914.65` | `161.36` | `143.44` | `47.26%` | **`61.97`** |
| 5 | GOLDMAN SACHS BANK USA | `33124` | `789.72` | `55.49` | `54.54` | `50.38%` | **`33.40`** |
| 6 | STATE STREET BANK&TRUST CO | `14` | `397.45` | `28.80` | `20.32` | `49.84%` | **`16.20`** |
| 7 | BANK OF NEW YORK MELLON | `639` | `392.89` | `28.51` | `21.59` | `49.82%` | **`15.99`** |

### 3. Eisenberg-Noe (2001) Interbank Clearing & RAS Topology Sensitivity (`30,000` Solves)

| RAS Topology | Active Links (Density) | Mean Row HHI | RAS Marginal Error | Mean Total Defaults | Mean Contagion Defaults ($\ge 2$ rd) | Scenarios w/ Contagion | Mean Shortfall ($B) | 99th Pct Shortfall ($B) | Mean Picard Rounds |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense MaxEnt RAS** | `2,450` (`100.0%`) | `0.1674` | `4.95e-14` | `4.195` | `1.064` | `12.17%` | `$114.68B` | `$1,609.09B` | `6.82` |
| **Medium Density RAS** | `1,580` (`64.5%`) | `0.1840` | `6.95e-14` | `4.217` | `1.086` | `12.14%` | `$114.61B` | `$1,609.39B` | `6.73` |
| **Sparse Core-Periphery RAS** | `644` (`26.3%`) | `0.2600` | `4.71e-14` | `4.214` | `1.083` | `12.01%` | `$113.64B` | `$1,610.35B` | `6.50` |

- Across all three topologies, `12.0%–12.2%` of stress scenarios trigger second-or-higher-round contagion cascades (up to `37` contagion defaults in extreme tail shocks). Sparse core-periphery concentration (`HHI = 0.2600` vs `0.1674`) slightly reduces mean shortfall (`$113.64B` vs `$114.68B`) via faster isolation of peripheral shocks, while raising 99th-percentile tail shortfall (`$1,610.35B` vs `$1,609.09B`) when money-center hubs fail.
- Custody/trust-heavy wholesale banks (`STATE STREET BANK&TRUST CO` `14.0%`, `BANK OF NEW YORK MELLON` `13.2%`, `NORTHERN TRUST CO` `11.4%`) exhibit the highest scenario default frequencies due to thin Tier-1-to-wholesale-obligation ratios relative to retail-deposit-funded peers.

---

## Native Apple Silicon Performance (`Apple M5 Max`, `CNTVCT_EL0`)

All three binaries execute the **exact same algorithm**, active-row bootstrap compaction, tolerances (`tol = 1e-13`), pre-touched `MAP_PRIVATE|MAP_ANON` buffers, and `CNTVCT_EL0` hardware cycle-counter boundaries (median of 3 timed trials + 1 untimed warmup, strictly from [`results/benchmark_receipts.json`](results/benchmark_receipts.json)):

| Engine | Compiler / Flags | Binary Size | Total (ms) | QR + 1,000x Boot (ms) | SRISK + 30k EN (ms) | Speedup vs Scalar C | Speedup vs NEON-C |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dist/covar_c`** | `clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize` | `50,760 B` | `13,970.70` | `13,826.68` | `144.02` | `1.00x` | `0.35x` |
| **`dist/covar_c_simd`** | `clang -O3 -mcpu=native` (`<arm_neon.h>`) | `50,768 B` | `4,871.77` | `4,746.72` | `125.05` | `2.87x` | `1.00x` |
| **`dist/covar_arm64`** | Raw ARM64+NEON (`0` libc/libm/dylibs, `202` NEON insns) | **`16,752 B`** | **`2,424.91`** | **`2,357.14`** | **`67.78`** | **`5.76x`** | **`2.01x`** |

### Why Raw ARM64+NEON Beats Fair `-O3 -mcpu=native` NEON-C by `2.01x`
1. **Register-Blocked 4×4 FP64 NEON SYRK/GEMM Gram Microkernel (`v16..v31`)**: Computes the symmetric normal-equations matrix $H = X^\top Q X$ in 3–4 streaming passes (16 independent FP64 FMA accumulators, zero spills) instead of 36–45 separate dot products, cutting L1 column reads by ~3×.
2. **Fused Single-Pass $X\beta$ GEMV (`Lgemv_p8` / `Lgemv_p9`)**: Keeps all 8–9 column pointers in GP registers and $\beta$ in `v16..v20` with post-indexed `ldp`/`stp` and indexed-lane `fmla.2d`, eliminating 89% of intermediate memory stores.
3. **4-Column Fused `XQ` / `r_p` / `rhs` Pass & Branchless NEON Step-Length Reductions**: Replaces unpredictable branch-heavy scalar primal/dual step-length scans with 4 independent branchless `fcmlt.2d` + `fdiv.2d` + `bsl.16b` + `fminnm.2d` chains that overlap division latency across M5 Max's FP pipes.
4. **4×8 Register-Blocked Eisenberg-Noe Clearing Microkernel (`1.84x` vs NEON-C)**: Processes 4 rows of $\Pi^\top \times$ 8 scenarios simultaneously in 16 accumulators (`v16..v31`) with unrolled `j+2` post-indexed loads and indexed-lane `fmla.2d vD, vN, vM.d[0/1]` (zero `dup` broadcasts).

---

## Numerical Verification & Hardening

- **Exact LP Accuracy**: Max coefficient difference across all 20 empirical quantile regressions vs `scipy.optimize.linprog(method="highs")` is **`5.369e-10`**; check-loss is strictly lower than `statsmodels.regression.quantile_regression.QuantReg` IRLS (which hits a `1e-6` Huber smoothing floor / cycling on `q=0.01`).
- **Cross-Engine Parity**: `dist/covar_arm64` matches `dist/covar_c_simd` to `4.26e-14` on all 20 point-estimate QR vectors, `2.49e-14` on all 30,704 weekly VaR/$\Delta\text{CoVaR}$ points, `1.46e-11` on SRISK, and `0.0` (bit-exact) on all 30,000 Eisenberg-Noe clearing shortfalls and default counts.
- **Subnormal Math Probe (`flags == 1`)**: Directly verified subnormal `exp` (`-720.0 -> 2.032e-313`, max rel err `1.19e-15`) and subnormal `log` (`5e-324 -> -744.4401`, max rel err `0.0`).
- **8 Hardening Controls**: TOCTOU-free `open(O_WRONLY|O_CREAT)` (no `O_TRUNC`) + `fstat64` `(st_dev, st_ino)` aliasing guard before `ftruncate` + checked `SYS_CLOSE`; private `MAP_PRIVATE|MAP_ANON` input read copy; IEEE-754 `0x7FF` input & output finiteness checks; spotless `objdump -d` (`0` `x18`, `0` `udf`); exact deterministic exit codes `2..17` tested across all 3 binaries (`19/19` pytests passing).

---

## Scope, Limitations & Where We Lose

- **Charter-Level vs. Holding-Company SRISK Proxy**: FDIC Call Reports cover bank subsidiaries (`ACTIVE:1 AND INSFDIC:1`) with book equity (`EQTOT`) rather than publicly traded Bank Holding Company (BHC) market capitalization. Our SRISK therefore uses a leverage-modulated sector-beta balance-sheet proxy rather than V-Lab's DCC-GJR-GARCH equity-market SRISK; non-bank broker-dealer and holding-company liabilities (e.g., parent debt or repo subsidiaries outside the insured bank charter) are excluded.
- **RAS Bilateral Reconstruction Caveat**: Interbank bilateral matrices $L_{ij}$ are maximum-entropy / core-periphery reconstructions from public FDIC marginals (`FREPO + CHBAL`, `FREPP + OTHBRF`), not confidential FR Y-15 / Fedwire bilateral exposures. True interbank contagion can differ materially if actual counterparty concentration exceeds our `26%` sparse core-periphery scenario, or if fire-sale/collateral-haircut channels dominate direct solvency contagion.
- **Equal-Weighted Sector System Proxy**: The 4-sector financial system return $X_t^{\text{sys}}$ averages the four value-weighted Kenneth French financial industry portfolios (`Banks`, `Insur`, `RlEst`, `Fin`) rather than reconstructing market-cap weights across individual CRSP institutions; individual-institution CoVaR requires paid CRSP/Compustat data not used here.
- **Integer-Weighted Bootstrap LP Flat Faces**: Under integer circular-block bootstrap weights $w_t^{(b)} \in \{0, 1, 2, \dots\}$, 6 out of 4,000 bootstrap pairs lie on a flat optimal LP face where FP summation order between scalar and NEON selects distinct vertices with identical check-loss (`< 1e-13` objective difference, `< 1e-6` effect on bootstrap SE/CI).
- **Where Raw ARM64+NEON Loses**:
  1. **Portability**: `dist/covar_arm64` targets macOS Apple Silicon (`arm64-apple-darwin`) exclusively and uses raw Darwin `SVC #0x80` syscall numbers; it will not run on Linux ARM64 or x86-64.
  2. **Multi-Core Scaling**: All three binaries are intentionally single-threaded (`CNTVCT_EL0` single-core throughput comparison). On an M5 Max with 12+ performance cores, a multi-threaded C/Rust/Accelerate implementation parallelizing the $B = 1{,}000$ bootstrap draws and `30,000` clearing scenarios across cores would beat single-threaded `dist/covar_arm64` by `6x–10x`.
  3. **Maintainability & General Dimensions**: The 4×4 Gram and fused GEMV fast paths are hand-specialized for $P \in \{8, 9\}$ (falling back to a clean general NEON loop for other $P \in [2, 11]$). For arbitrary high-dimensional $P \gg 11$ quantile regressions, Apple AMX / Accelerate `dgemm` + `dpotrf` would surpass hand-written NEON.

---

## Reproducibility

```bash
# 1. Verify pinned primary datasets (strictly read-only, fail-closed)
python3 scripts/fetch_data.py --verify

# 2. Run complete verification gate (build all 3 binaries, hygiene audits, parity, 19 pytests)
./scripts/verify.sh

# 3. Re-run full multi-trial hardware benchmarks and regenerate charts
COVAR_REBENCH=1 ./scripts/verify.sh
```

**Author:** Md Deluair Hossen (`deluair@users.noreply.github.com`)
