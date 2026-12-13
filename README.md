# Predictive Model for Logistics Spend

Weekly forecast of air freight spend per carrier/forwarder using
[Prophet](https://facebook.github.io/prophet/), validated against simple
baselines and added up bottom-up into a total spend forecast.

> **About the data.** This is a cleaned-up version of an exploratory project I
> did on the Global Logistics team at HPE. The original data was confidential
> company data, so it is **not included**, and neither are any results from it.
> The repository ships with a **synthetic dataset** that has the same layout,
> so every step can be run. Numbers and charts you get from it describe the
> synthetic data only.

## Context

The team had about a year and a half of weekly logistics spend records and
wanted to know whether future spend could be anticipated per vendor. The
project was at an early stage, with no structure yet, so the work was to
explore the data and propose a way forward:

1. Explore and clean the data (first in Power Query / Power BI, reusing the
   rules from the Global Logistics Spend Report).
2. Split by transport mode. Air spend is in dollars, while ocean and ground
   records used other units (containers, weight), so only air is modelled.
3. Model weekly spend per vendor with Prophet and check its accuracy.
4. Test whether anything besides time helps, such as the vendor's mix of
   trade lanes (origin region → destination region).

## Approach

```
transactions.csv
   │  filter: Mode = AIR or blank
   ▼
weekly spend per vendor  (weeks start Monday; weeks without shipments = 0)
   │
   ├─► holdout validation: last 12 weeks, Prophet vs baselines (WAPE, RMSE)
   │
   ├─► Prophet per vendor with ≥ 60 weeks of history, 20-week forecast
   │        └─► sum of vendors = bottom-up total forecast
   │
   └─► lane experiment: Prophet with / without lane-share regressors
```

* **Model.** Prophet with a linear trend, a moderately flexible trend
  (`changepoint_prior_scale = 0.1`), no weekly/daily seasonality (each point is
  already a weekly total) and yearly seasonality only when there are at least
  two years of history. Forecasts are clipped at zero.
* **Baselines.** Last week repeated, 8-week moving average, and the same weeks
  one year earlier (seasonal naive). A forecast is only worth using if it
  beats them.
* **Metrics.** WAPE (total absolute error ÷ total spend) is the main measure.
  RMSE (root mean squared error, in dollars) shows how badly the large misses
  hurt, since it weighs a missed spike much more than several small errors.
  Prophet and the baselines are compared on both, and the two can pick
  different winners. MAPE is also reported, but weeks with little spend make
  it unstable.

## What I learned

The original model did not reach useful accuracy. I still think the
approach was right, and these are the conclusions I took from it:

* **Seasonality mattered** (holidays, peak season, events), but with only
  about 1.5 years of data there is a single yearly cycle to learn from. Prophet
  can fit it but cannot tell a real pattern from a one-off.
* **Adding region or lane detail led to overfitting.** The lane breakdown did
  not improve the forecast. Spend seems to be driven more by things outside
  the data, such as demand, contracts and operational constraints.
* **Validation needs a baseline.** At the time I only looked at MAPE. Comparing
  against naive forecasts, as this version does, is what shows whether a
  model adds anything.

## Changes from the original notebook

| Issue in the first version | Fix |
|---|---|
| `isin(["AIR", "", None])` never matches missing values (NaN) | Blank modes matched with `isna()` |
| `prophet_df = ...rename(...)` followed by `[["ds", "y"]]` on a new line, so the column selection never ran | Single `to_prophet()` helper |
| Weeks with no shipments were missing rows; Prophet interpolated over them | Missing weeks filled with 0 spend |
| Yearly seasonality forced on with < 2 years of data | `"auto"`: only on with ≥ 2 years |
| Only MAPE, no reference point | WAPE, RMSE, MAE and bias, compared against three baselines |
| Vendors with short history silently dropped from the total | Skipped vendors listed, and the share of spend covered is reported |
| Lane regressors used lane *spend*, which adds up to the target (leakage), and the "with lanes" forecast was never recomputed or scored | Lane *shares* as regressors, scored on the same holdout as the plain model |
| All logic in notebook cells, copy-pasted between sections | Reusable package in `src/spend_forecast`, CLI script and a notebook that walks through it |

## Repository layout

```
├── run_forecast.py              # full pipeline from the command line
├── notebooks/forecasting.ipynb  # step-by-step walkthrough with charts
├── src/spend_forecast/
│   ├── config.py                # column names and settings
│   ├── data.py                  # loading, filtering, weekly aggregation
│   ├── models.py                # Prophet wrapper, vendor loop, baselines
│   ├── evaluation.py            # metrics and holdout validation
│   └── lanes.py                 # lane-share experiment
├── scripts/generate_sample_data.py
├── data/                        # sample data and expected schema
└── outputs/                     # created by run_forecast.py
```

## How to run

Requires Python 3.10 or later.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python run_forecast.py                     # uses data/sample_transactions.csv
jupyter notebook notebooks/forecasting.ipynb
```

To use your own data, export it with the columns described in
[`data/README.md`](data/README.md) (or change the names in
`src/spend_forecast/config.py`) and run:

```bash
python run_forecast.py --data path/to/transactions.csv --horizon 20 --min-weeks 60
```

To regenerate the synthetic data: `python scripts/generate_sample_data.py`.

## Possible next steps

* Rolling-origin backtests (several cutoffs) instead of a single holdout.
* Holiday and peak-season calendars as Prophet holidays.
* Forecast the total directly and compare it with the bottom-up sum.
* Drivers from outside the spend data: shipment volumes, contract rate
  changes, fuel surcharges.

## Tools

Python (pandas, NumPy, Prophet, matplotlib). The original data was
extracted with SQL from SAP and internal repositories and explored in
Power BI.

## License

[MIT](LICENSE)
