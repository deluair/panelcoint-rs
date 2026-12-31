# Data attribution

World Bank, World Development Indicators, GDP (current US$),
[NY.GDP.MKTP.CD](https://data.worldbank.org/indicator/NY.GDP.MKTP.CD).
Packaged by [DataHub](https://datahub.io/core/gdp) and distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The repository MIT
license covers code. The World Bank does not endorse this project.

The checked-in extract of [gdp.csv](https://raw.githubusercontent.com/datasets/gdp/master/data/gdp.csv)
retains code, year and dollar value for the 149 series with complete observations
from 1960 through 2024, including aggregates. It drops names and sorts by code
and year. The benchmark measures correlation of annual log changes. The parity
checks pair log levels for Canada/US, Australia/China, France/UK and Brazil/Argentina.
These pairs exercise the estimators without asserting an economic relationship.
