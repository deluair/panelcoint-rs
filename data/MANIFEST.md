# Empirical inputs

## Daily US industry portfolios

**VERIFIED, 2026-12-30 (US Eastern).** [Kenneth R. French Data Library, 49 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), [daily archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip), member `49_Industry_Portfolios_Daily.csv`. The archive header identifies the **202610 CRSP database**. The source archive is updated over time.

The committed file is a lossless `gzip -n -9` compression of the staged `ff49_daily_2000_2026.csv`. Its 6,748 data rows run from 2000-01-03 through 2026-10-30. The 50 columns are the trading date (YYYYMMDD) and 49 industry returns in source order. Every date, portfolio label and all 330,652 observations matched the archive's “Average Value Weighted Returns -- Daily” section after exact decimal division by 100. No missing returns or duplicate dates. No weekends, holidays or other rows were inserted. Each rolling window counts trading sessions. Data credit belongs to Eugene F. Fama and Kenneth R. French. The repository MIT license applies to code.

| File | SHA-256 |
|---|---|
| Source ZIP at verification | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
| Staged CSV, uncompressed | `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` |
| [Committed gzip](ff49_daily_2000_2026.csv.gz) | `7669d89f280866be3adf11494b3d513ef830010a17d441eb26cf6433fa458817` |

## Annual GDP

**VERIFIED locally, 2026-12-30.** [Existing extract](../benchmarks/gdp.csv) from commit `5fd0ea9de030b81fd18843a25df731ca515af7bd`, [attribution and extraction](../benchmarks/DATA.md). World Bank [GDP in current US dollars](https://data.worldbank.org/indicator/NY.GDP.MKTP.CD), distributed via DataHub. 9,685 data rows, three columns (unit, year, GDP), 149 complete series including aggregates, annual observations from 1960 through 2024. SHA-256 `35bb6998840f5e17a1fd0e2c5dfc847bc250f36d7863683dc0b277396a746d0e`. **COULD NOT CONFIRM** the original WDI release vintage from the existing extract. The commit pins the exact local snapshot.
