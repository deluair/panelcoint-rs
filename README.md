# panelcoint-rs

Panel unit roots, residual and error-correction cointegration tests, and long-run slope estimation in Rust. The library uses nalgebra for dense factorizations and Rayon for seeded null simulations and bootstrap draws. The CLI reads local long-format data.

## Run

```sh
cargo build --release --locked --bins
target/release/panelcoint cd benchmarks/gdp.csv
target/release/panelcoint roots benchmarks/gdp.csv 1 3 1999
scripts/verify.sh
# Verification also builds target/pairs.csv from observed log GDP levels.
target/release/panelcoint dols target/pairs.csv 1 3 999 1
target/release/panelcoint block target/pairs.csv 1 3 999 1 4 42
```

Use a header and unquoted comma-separated fields in the order `unit,time,y,x1,...,xk`. Time is an integer index. Within each unit, rows must be consecutive and increasing. Unit order in CLI vectors is lexicographic. Supply residuals as `y` for residual dependence diagnostics. Only slope and cointegration methods require regressors.

```text
panelcoint METHOD FILE [lags] [bandwidth] [draws] [leads] [order] [seed]
defaults                 1      3           999     0       1       42
```

Order selects the PANIC factor count, circular block length, or sieve VAR order. Lags count lagged differences in ADF and Johansen regressions. CLI output is human-readable. Use the typed API for applications.

## Library

Add `panelcoint-core = { git = "https://github.com/deluair/panelcoint-rs" }` to your dependencies.

```rust
use panelcoint_core::{Panel, Unit, Result, longrun::*};

fn analyze(units: Vec<Unit>) -> Result<Estimate> {
    let panel = Panel::new(units)?;
    let fit = estimate(&panel, Method::Dols { leads: 1, lags: 1 },
                       Pool::Weighted, 3)?;
    Ok(fit)
}
```

Each `Unit { start, y, x }` holds one dependent series and a vector of regressor columns. At least two units and eight observations per unit are required. Regression degrees of freedom impose further limits. Unequal starts and ends are supported. CD and LM use pairwise overlaps of at least three dates. CIPS, PANIC and joint bootstrap draws use the intersection of all units, including the observed bootstrap statistic. Other procedures use unit-specific spans.

## Methods and interpretation

| CLI | Calculation |
|---|---|
| `cd` | Pesaran CD (2004 independence and 2015 weak-dependence interpretation) sums √Tᵢⱼ ρᵢⱼ over usable pairs and divides by √pairs. Breusch–Pagan LM sums Tᵢⱼ ρᵢⱼ². |
| `slope` | Pesaran–Yamagata modified Swamy dispersion around weighted fixed effects, with asymptotic and finite-T delta scaling. |
| `roots` | Levin–Lin–Chu pooled residual t with Table 2 intercept adjustments, Im–Pesaran–Shin standardized mean ADF, Breitung forward orthogonal deviations on AR-filtered changes, Maddala–Wu Fisher ADF and Phillips–Perron, and heteroskedastic Hadri. Only Hadri has stationarity as its null. |
| `cips` | [Pesaran CADF](https://doi.org/10.1002/jae.951) includes the lagged cross-sectional mean and current and lagged changes of that mean. CIPS averages untruncated unit t statistics. |
| `panic` | [Bai–Ng PANIC](https://users.ssc.wisc.edu/~behansen/718/BaiNg2004.pdf) extracts principal components in differences and reintegrates factors and residuals. Reports ADF, pooled idiosyncratic Fisher and corrected MQ statistics for multiple factors. Test MQ from largest to smallest dimension. |
| `pedroni` | Within-panel v, rho, PP and ADF and between-panel rho, PP and ADF. Scaled raw statistics plus simulated null tails in that order. Only v is right-tailed. |
| `kao` | Common within slope, pooled residual DF and ADF, and short- and long-run conditional variance adjustments. Returns five [Kao statistics](https://www.stata.com/manuals/xtxtcointtest.pdf). |
| `johansen` | Rank-zero trace and maximum eigenvalue from squared canonical correlations after projecting out lagged differences and an unrestricted constant. Combines each set of unit probabilities by −2 Σ log pᵢ. |
| `ecm`, `block`, `sieve` | [Westerlund](https://www.stata-journal.com/sjpdf.html?articlenum=st0146) Gτ, Gα, Pτ, Pα. Group tests average unit results. Panel tests pool residualized lagged levels and changes with long-run scale correction. Bootstrap lower tails use synchronized blocks of centered differences or resampled innovations from unit VARs in differences. |
| `fmols`, `dols` | FMOLS removes Ωᵤₓ Ωₓₓ⁻¹ Δx from y and corrects the score for one-sided covariance. DOLS projects levels off leads and lags of differences, including the current change. Both return pooled, inverse long-run variance weighted and equal-weight group-mean slopes with standard errors. |

All HAC estimates use Bartlett weights 1 − j/(bandwidth + 1). The Monte Carlo reference for IPS moments, Fisher probabilities and Pedroni tails uses independent Gaussian random walks with matching lengths. Empirical tails use (hits + 1)/(draws + 1). Increase draws for tail work. The bootstrap imposes no cointegration by integrating resampled changes. Set `RAYON_NUM_THREADS` to control concurrency.

## Measured kernel

[Same-host results and compiler versions](benchmarks/results.json) for 149 complete [World Bank GDP series](benchmarks/DATA.md), 64 annual log changes and 11,026 pairs. Each sample averages 100 in-process evaluations after three warmup batches. Medians use nine samples. Data preparation, process startup and compilation are excluded.

<!-- measurements -->

| Implementation | Median µs | Rust speedup |
|---|---:|---:|
| Rust release | 69.501 | 1.00× |
| Clang -O3 | 119.530 | 1.72× |
| Python / SciPy DSYRK | 85.392 | 1.23× |
<!-- end measurements -->

Rust, Clang and an ordered NumPy reduction must match bit for bit. The timed SciPy BLAS reduction uses a different summation order. Its results must agree to relative tolerance 2×10⁻¹³ plus absolute tolerance 10⁻¹¹ and share the seven-decimal checksum. Only the normalized CD/LM kernel is timed. Dense model fitting and bootstrap draws allocate work matrices.

## Scope

This release implements individual intercepts with fixed lag and bandwidth choices. It does not fit deterministic trends, select orders automatically, impute interior gaps or implement the full Johansen rank sequence. CIPS is a statistic, with critical values dependent on the panel design. LLC interpolates published moments from T=25 to 500 and clamps outside that range. Unequal-length LLC and Pedroni scaling and average-T pooled ECM scaling are extensions of balanced formulas. Common-date trimming can discard substantial data.

First-generation inference, Gaussian null simulations and reported slope standard errors assume independent units. Cross-sectional dependence, breaks, a nearly singular design or an unstable sieve can invalidate inference. Numerical agreement with independent formula implementations does not establish finite-sample size or EViews equivalence.

Run `scripts/verify.sh` with Rust, rustfmt, Clippy, Clang, Python, NumPy and SciPy. All gates run locally. See the [codebase ledger](docs/CODEBASE_LEDGER.md) for coverage. Code is [MIT licensed](LICENSE).
