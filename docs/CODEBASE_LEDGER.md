# Codebase ledger

## Architecture and conventions

| Path under `crates/panelcoint-core/src` | Contract |
|---|---|
| `lib.rs` | Validated contiguous units, common-date trimming, scaled column-pivoted QR, Bartlett covariance and deterministic SplitMix64 draws |
| `input.rs` | Long CSV, JSON records, wide session CSV, optional gzip. Strict gaps by default, explicit end trimming or longest complete run. Unit order is lexical. |
| `diagnostics.rs` | Pairwise CD/LM with compensated sums, weighted slope dispersion and rolling intercept DF. Unit-major rolling output uses one row per unit and one column per window. |
| `roots.rs` | LLC, IPS, Breitung, Maddala–Wu, Hadri, CADF/CIPS and PANIC. Order selection uses nested QR on common dates and a full selected-lag refit. |
| `cointegration.rs` | Pedroni, Kao and rank-specific Johansen statistics. Parallel simulations share sorted null distributions for matching lengths within each rank. |
| `ecm.rs` | Westerlund group and panel statistics. Synchronized circular block or VAR draws over the common sample. |
| `longrun.rs` | Transformed FMOLS/DOLS scores, pooled, weighted and group-mean estimates, long-run, HC, HAC, cluster and pairs bootstrap covariance |

`crates/panelcoint-cli/src/main.rs` dispatches methods. Long time indices are consecutive integers. Wide dates are ordered labels and each row is one session. Unit-specific endpoints are permitted. CIPS, PANIC and joint bootstrap samples use the intersection. The GDP fixture uses current US dollars. The industry fixture stores decimal returns. See [source, release and SHA-256 records](../data/MANIFEST.md).

## Resolved, 2026-12-30 (US Eastern)

- **VERIFIED.** The old reader split lines on commas and assumed sorted, complete data. The replacement handles quoted CSV, JSON, compressed input, unsorted long records and explicit missing-value policies. It rejects duplicates. Wide ingestion writes directly to columns.
- **VERIFIED.** Exact response copies could give tiny positive DOLS standard errors. Fits now check residual variation against rounding error, detect rank after column scaling and restore coefficient order after pivoting. Weighted slope and Kao fits use stacked regressions. Cholesky information matrices are equilibrated.
- **VERIFIED.** The old LLC calculation used the ADF covariance scale, original unit lengths and a fictitious 500-period endpoint. [Levin, Lin and Chu (2002), equations 4 and 12 and Table 2](https://cpb-us-e1.wpmucdn.com/sites.dartmouth.edu/dist/5/2061/files/2019/06/Levin-Lin-Chu-2002-JEconometrics-panel-unit-root-tests.pdf) use the effective regression count and an asymptotic final row. Interpolation above 250 is linear in inverse length. Below 25 the nearest row is used. The unequal-span extension uses average effective length.
- **VERIFIED.** AIC/BIC lag selection is repeated in IPS and Fisher ADF draws. PANIC rejects exhausted factor and residual ranks. Johansen projects all response columns against shared controls and uses bounded SVD. Sieve bootstrap rejects unstable companion eigenvalues. Bootstrap paths reuse buffers within Rayon tasks.
- **VERIFIED.** Balanced CD/LM previously repeated normalization for each pair. The fast path standardizes each unit once. Pair sums use compensation. Unbalanced data retain overlap-specific centering. Rolling DF updates sums and cross-products in blocks of 1,024 windows, rebasing on the first level of each block. Above the parallel threshold, Rayon processes disjoint units.
- **VERIFIED.** The original benchmark covered a small normalized GDP kernel with generic Clang flags. Native builds now run both that kernel and the full industry rolling workload. The local verification script rejects tracked runner artifacts and hosted workflow files.

## Verification, 2026-12-30 (US Eastern)

**VERIFIED** on Apple M5 Max. [Machine-readable receipt](../benchmarks/results.json) contains actual toolchains, input and output hashes, nine samples per implementation, speed ratios and absolute errors. Timing excludes startup, input preparation and serialization. The JSON timestamp is UTC.

- `scripts/verify.sh` runs rustfmt, Clippy with warnings denied, seven release integration tests, release binaries, native Clang and the two Python checks. No hosted CI.
- `benchmarks/parity.py` checks 53 statistics against independent calculations on four log GDP pairs. Coverage includes raw and adjusted LLC, ADF, PP, Hadri, CADF, both Johansen ranks, six long-run slope estimates, four ECM statistics, seven Pedroni statistics and Kao ADF. It also checks 48 lag-search values against statsmodels and eight pooled DOLS standard errors against statsmodels or explicit leverage and deletion calculations. Other covariance combinations have slope-invariance and finite positive SE checks.
- `benchmarks/check.py` requires native bit agreement, independent ordered NumPy agreement for GDP, absolute errors at most 1e-10 against timed vectorized Python, and 196 independent statsmodels DF comparisons. The whole-sample industry CD/LM check uses integer cross-products in basis points. Empirical and speed tables regenerate from the same run.
- Manual CLI checks used actual GDP records in reverse order, missing tokens, a gap, a duplicate key, duplicate regressors and a response copied into the design. CSV and JSON agreed across 15 methods. All 318,353 industry output labels and window endpoints matched the source calendar.

## Remaining limits, 2026-12-30

- **High, inference.** Deterministic trends, CIPS critical-value surfaces and fitted rank-constrained Johansen bootstraps are outside this implementation. Rank calibration uses Gaussian walks plus independent stationary Gaussian levels. First-generation and cluster inference assume independent units. Post-selection LLC and Breitung have no additional size correction.
- **Medium, external validation.** Rscript was absent from PATH. No EViews or Stata validation was conducted. Results establish parity for the listed quantities. They do not establish finite-sample coverage. The GDP kernel did not achieve a tenfold advantage over SciPy.
- **COULD NOT CONFIRM** the WDI publication vintage of the pre-existing GDP extract. Its commit and byte hash are pinned in the manifest.
