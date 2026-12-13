# Data

`sample_transactions.csv` is **synthetic**. It was made by
`scripts/generate_sample_data.py` (seed 42) and does not contain any real
company data. It covers 78 weeks and 8 invented vendors. Two of the vendors
start late, so they have less than the 60 weeks needed and are skipped by
the model.

## Expected schema

One row per transaction:

| Column | Type | Example | Used for |
|---|---|---|---|
| `Date` | date | `2023-01-02` | grouped into weeks starting on Monday |
| `Carrier_Forwarder` | text | `Carrier A` | one series per vendor |
| `Mode` | text | `AIR`, `OCEAN`, `GROUND` or blank | only `AIR` and blank are kept |
| `Origin_Region` | text | `EMEA` | lane experiment |
| `Destination_Region` | text | `AMS` | lane experiment |
| `Total Actual` | number | `5230.75` | spend in USD |

If your columns have other names, change them in
`src/spend_forecast/config.py`.

Real data files placed in this folder are ignored by Git (see
`.gitignore`), except the sample file.
