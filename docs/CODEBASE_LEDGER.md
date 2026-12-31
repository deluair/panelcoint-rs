# Codebase ledger

## Module map

| Path | Responsibility |
|---|---|
| `crates/panelcoint-core/src/lib.rs` | Validated contiguous panels, common dates, thin QR with rank checks, Bartlett one-sided and symmetric covariance, SplitMix64 and Gaussian walks |
| `diagnostics.rs` | Pairwise CD and LM, eight-lane normalized dot products, weighted slope dispersion |
| `roots.rs` | ADF and PP, pooled score and null moments, forward deviations, Hadri partial sums, CADF and SVD factor decomposition, corrected MQ eigenproblem |
| `cointegration.rs` | Pedroni pooled and unit residual scores, Kao common regression, Johansen canonical correlations and Gaussian null simulation |
| `ecm.rs` | Lag and lead design, four ECM statistics, synchronized circular blocks and VAR sieve draws |
| `longrun.rs` | FMOLS one-sided bias and endogeneity corrections, DOLS partial regression, pooling and covariance |
| `crates/panelcoint-cli/src/main.rs` | Long-format reader, date checks and method dispatch |
| `benchmarks/` | Attributed GDP extract, Rust/C timing drivers, SciPy checks, raw samples and toolchain metadata |

## Local verification receipt

`scripts/verify.sh` passed on Apple M4 with Rust 1.101.0. The script checks tracked runner files and hosted workflow paths, formatting, Clippy with warnings denied, locked release tests, release binaries, Clang, SciPy parity and benchmark regeneration. It updates the README table and [JSON receipt](../benchmarks/results.json).

Seven release integration tests in `crates/panelcoint-core/tests/panel.rs` passed.

- Pairwise overlap counts and normalized CD/LM agree on balanced data.
- Invalid observations, redundant regressors and infeasible windows return errors.
- Differenced PANIC factors are orthogonal to estimated idiosyncratic changes.
- Unequal unit spans exercise first- and second-generation roots, slope dispersion and cointegration.
- Both estimators preserve slope and standard-error units under regressor rescaling. Group means equal averages of unit slopes.
- One and three Rayon workers give identical seeded block and sieve probabilities.
- Two-regressor covariance symmetry, common-trend regression value and Pedroni tail bounds hold.

`benchmarks/parity.py` independently fits least-squares systems with SciPy and checks ADF, PP, Hadri, CADF, rank-zero trace and maximum eigenvalue, all six pooled slope choices, all four ECM statistics, seven Pedroni statistics and Kao ADF at absolute and relative tolerances of 2×10⁻⁸.

`benchmarks/check.py` verifies exact ordered IEEE-754 results against NumPy for Rust and C and checks the timed BLAS result separately. The shared decimal CD/LM checksum was `248.0687634/95251.8264486`. Timings cover the normalized pair kernel only. No commercial-software output or external statistical certification is implied.
