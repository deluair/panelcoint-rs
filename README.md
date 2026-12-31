# panelcoint-rs

Rust library and CLI for panel dependence diagnostics, unit roots, cointegration and long-run slopes. Each unit can have a different start and end date.

## Empirical results

The [daily industry file](data/MANIFEST.md) contains 330,652 value-weighted US portfolio returns from the October 2026 CRSP vintage. Across 49 industries and 6,748 sessions, the 1,176 pairwise correlations give **CD 1,562.183330** and **LM 2,602,649.011925**. Both statistics use raw decimal returns. Their common movement matters when interpreting tests calibrated for independent units.

The rolling regression fits Δy on an intercept and lagged y, with no extra lagged differences. The table shows t statistics for the coefficient on lagged y. Each of the 6,497 windows contains 252 sessions and 251 regression observations. The first runs from 2000-01-03 through 2000-12-29 and the last from 2025-10-30 through 2026-10-30.

<!-- empirical -->

| Industry | First window DF t | Last window DF t |
|---|---:|---:|
| Agric | -15.566224 | -13.663294 |
| Oil | -16.367893 | -16.111274 |
| Banks | -15.001141 | -15.574176 |
| Softw | -15.521304 | -13.483121 |

<!-- end empirical -->

The oil portfolio's statistic changed less between these two windows than the agriculture portfolio's. These are descriptive comparisons of returns. They do not establish stationarity of price levels. The overlapping windows share observations.

A separate [World Bank GDP extract](benchmarks/DATA.md) covers 1960–2024. The regressions below pair log GDP in current US dollars for Canada/US, Australia/China, France/UK and Brazil/Argentina, with the first country as the dependent variable. The Bartlett bandwidth is three. DOLS includes the current difference, one lead and one lag.

| Slope estimator | Pooled | Inverse variance weighted | Group mean |
|---|---:|---:|---:|
| FMOLS | 0.898184 | 0.979009 | 1.006818 |
| DOLS | 0.889896 | 0.971707 | 1.003738 |

Both pooled slopes are below the corresponding equal-weight mean. The four pairs exercise the estimators. Their selection supplies no economic identification or evidence of cointegration.

## Reproduce

```sh
cargo build --release --locked --bins
target/release/panelcoint cd data/ff49_daily_2000_2026.csv.gz --wide
target/release/panelcoint rolling-df data/ff49_daily_2000_2026.csv.gz 252 --wide > target/rolling.csv

# Runs local gates and builds target/pairs.csv from the GDP extract
./scripts/verify.sh
target/release/panelcoint roots-bic target/pairs.csv 4 3 1999
target/release/panelcoint ranks target/pairs.csv 1 3 999
target/release/panelcoint fmols target/pairs.csv
target/release/panelcoint dols target/pairs.csv 1 3 999 1 --cov=crv3
target/release/panelcoint block target/pairs.csv 1 3 999 1 4 42
```

```text
panelcoint METHOD FILE [lags] [bandwidth] [draws] [leads] [order] [seed]
defaults                 1      3           999     0       1       42
```

- Long CSV has a header and positional columns `unit,time,y,x1,...,xk`. Quoted fields are supported. JSON is an array of objects with `unit`, `time`, `y` and the same named regressor keys in every record. JSON regressors sort lexicographically. Use a `.json` suffix. Both formats accept gzip via `.gz`.
- Long records sort by unit and integer period. Duplicate unit-period keys fail. For wide CSV use `--wide` with a strictly increasing, lexically sortable session label in column one and a dependent series in every remaining column. Consecutive rows define the trading calendar. Rolling output preserves those labels.
- Blank fields, a period, NA, N/A, NaN and null denote missing values. In JSON use null or a quoted token. The default rejects gaps. `--missing=trim` removes incomplete ends. `--missing=longest` retains each unit's longest complete consecutive run, choosing the earliest tie. Both report discarded input records. Neither joins observations across gaps.
- At least two units and eight complete periods per unit are required. Regression and lag windows impose further constraints. Output vectors follow lexicographic unit order. `order` sets the PANIC factor count, circular block length or sieve VAR order. `rolling-df` takes its window length in place of lags, default 252.

## Library

Add `panelcoint-core = { git = "https://github.com/deluair/panelcoint-rs" }` to your dependencies.

```rust
use panelcoint_core::{
    input::{load, Missing},
    longrun::{estimate_with, Covariance, Estimate, Method, Pool},
};

fn analyze(path: &str) -> Result<Estimate, Box<dyn std::error::Error>> {
    let data = load(path, false, Missing::Trim)?;
    let method = Method::Dols { leads: 1, lags: 1 };
    Ok(estimate_with(&data.panel, method, Pool::Weighted, 3, Covariance::Hac)?)
}
```

For in-memory data, construct `Panel::new` with a vector of `Unit { start, y, x }`. Each regressor is a separate column. The rolling kernel accepts unit-major slices and writes to a caller-owned buffer. Panel fits use scaled, column-pivoted QR and reject unidentified coefficients. The nested lag search preserves column order.

## Method guide

| CLI | Calculation and interpretation |
|---|---|
| `cd` | Pesaran CD sums √Tᵢⱼ ρᵢⱼ over usable pairs and divides by √pairs. Breusch–Pagan LM sums Tᵢⱼ ρᵢⱼ². Pairwise overlaps require three dates. The 2004 independence and 2015 weak-dependence interpretations use the same CD statistic. Supply residuals for residual diagnostics. |
| `slope` | Pesaran–Yamagata modified Swamy dispersion around a weighted fixed-effects slope with asymptotic and finite-T delta scaling. |
| `roots` | Levin–Lin–Chu pooled t and adjusted t, Im–Pesaran–Shin standardized mean ADF, Breitung forward deviations on AR-filtered changes, Maddala–Wu Fisher ADF and PP, and heteroskedastic Hadri. Only Hadri has a stationarity null. |
| `adf-aic`, `adf-bic`, `roots-aic`, `roots-bic` | Compare orders zero through the specified maximum on common dates within each unit. Refit at the selected order. The roots variants repeat selection under the IPS and Fisher ADF reference null. |
| `cips` | [Pesaran CADF](https://doi.org/10.1002/jae.951) includes the lagged cross-sectional mean and its current and lagged changes. CIPS averages untruncated CADF t statistics. |
| `panic` | [Bai–Ng PANIC](https://users.ssc.wisc.edu/~behansen/718/BaiNg2004.pdf) extracts principal components in differences and reintegrates factors and residuals. Reports ADF, idiosyncratic Fisher and corrected MQ statistics for multiple factors. Test MQ from largest to smallest dimension. |
| `pedroni` | Within-panel v, rho, PP and ADF and between-panel rho, PP and ADF. Scaled raw statistics and simulated tails in that order. Only v is right-tailed. |
| `kao` | Common within slope, pooled residual DF and ADF, short- and long-run conditional variance adjustments and five [Kao statistics](https://www.stata.com/manuals/xtxtcointtest.pdf). |
| `johansen`, `ranks` | Trace and maximum eigenvalue after projecting out lagged differences and an unrestricted constant. The first command tests rank zero. The second reports ranks zero through k−1 for k series. Fisher combinations use −2 Σ log pᵢ. |
| `ecm`, `block`, `sieve` | [Westerlund](https://www.stata-journal.com/sjpdf.html?articlenum=st0146) Gτ, Gα, Pτ, Pα. Bootstrap draws jointly resample centered differences in circular blocks or innovations from stable unit VARs in differences, then integrate under the null. |
| `fmols`, `dols` | FMOLS adjusts y for endogeneity and removes one-sided bias from the score. DOLS projects levels off leads and lags of differences. Both report pooled, inverse long-run variance weighted and equal-weight group slopes. |

### Long-run inference

`--cov=longrun` is the default. `hc0` through `hc3` and `hac` use transformed observation scores, including the FMOLS bias adjustment. HC2 and HC3 account for nuisance leverage. HAC uses within-unit Bartlett weights 1 − j/(bandwidth + 1).

`crv1` applies the cluster and residual degrees-of-freedom corrections. `crv2` uses inverse square-root cluster leverage in weighted slope space. `crv3` uses leave-one-unit-out deviations from the full estimate. For group means the three cluster estimates reduce to the sample covariance of unit slopes divided by the unit count. `bootstrap` resamples whole units with replacement using the requested draws and seed. These methods condition on the fitted transformations and weights. Few clusters can give unreliable inference.

## Same-host measurements

[Raw samples, versions, hardware, checksums and parity errors](benchmarks/results.json). Each median uses nine batches after three warmups. Each GDP batch averages 200 calls on 149 normalized series of 64 annual log changes. Each industry batch averages 40 calls producing all 318,353 rolling statistics. Input parsing, normalization, compilation, process startup and output serialization are outside the timers. Rust speedup equals the reference median divided by the Rust median.

<!-- measurements -->

| Workload | Engine | Median ms | Rust speedup | Max absolute difference vs Rust |
|---|---|---:|---:|---:|
| GDP CD / LM | Rust | 0.066889 | 1.00× | 0 |
| GDP CD / LM | Clang | 0.070825 | 1.06× | 0 |
| GDP CD / LM | SciPy DSYRK | 0.054371 | 0.81× | 2.84e-14 |
| Industry rolling DF | Rust | 0.143325 | 1.00× | 0 |
| Industry rolling DF | Clang | 0.171575 | 1.20× | 0 |
| Industry rolling DF | NumPy | 2.796719 | 19.51× | 2.74e-12 |

<!-- end measurements -->

Rust and Clang use native CPU tuning, the same eight-lane dot products, compensated pair sums and rolling moment recurrences. Rolling work is distributed by unit through Rayon and macOS dispatch on this host. NumPy uses vectorized cumulative sums. SciPy uses a symmetric BLAS product. The small GDP kernel favors SciPy here. The rolling speedup does not apply to the entire suite. Rscript was absent from PATH. No EViews or Stata timing was measured.

## Scope and verification

- Individual intercepts only. CIPS, PANIC and joint bootstraps use common dates. Other methods use unit-specific spans. CIPS requires design-specific critical values.
- [LLC equations 4 and 12 and Table 2](https://cpb-us-e1.wpmucdn.com/sites.dartmouth.edu/dist/5/2061/files/2019/06/Levin-Lin-Chu-2002-JEconometrics-panel-unit-root-tests.pdf) use the average effective sample length. The implementation clamps below 25, interpolates linearly to 250 and uses inverse length toward the infinite-sample limit thereafter. LLC and Breitung have no separate post-selection correction. Unequal-span pooling extends balanced formulas.
- IPS moments, Fisher unit-root probabilities and Pedroni tails use Gaussian walks. The rank-r Johansen reference uses r independent stationary Gaussian levels and k−r independent Gaussian walks. This is a simplified reference model. Simulated probabilities use (hits + 1)/(draws + 1). Set `RAYON_NUM_THREADS` to control concurrency.
- Common shocks and structural breaks can invalidate independent-unit inference. Numerical parity on these data does not certify finite-sample size, coverage or equivalence to commercial software.
- Run `./scripts/verify.sh` locally with Rust, rustfmt, Clippy, Clang and Python 3.11+ with NumPy, SciPy and statsmodels. Set `PYTHON` to select the interpreter. Verification refreshes both generated tables and the JSON receipt. [Codebase ledger](docs/CODEBASE_LEDGER.md) · [MIT license](LICENSE).
