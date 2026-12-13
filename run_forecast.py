"""Command-line pipeline: validate, forecast every vendor and save results.

    python run_forecast.py --data data/sample_transactions.csv

Outputs (in --out, default ``outputs/``):
    vendor_summary.csv    spend, weeks of history and share per vendor
    backtest.csv          holdout WAPE and RMSE of Prophet vs the best baseline, per vendor
    vendor_forecasts.csv  weekly forecast per vendor
    total_forecast.csv    bottom-up total (sum of vendor forecasts)
    total_forecast.png    history and forecast of total spend
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from spend_forecast import config as C  # noqa: E402
from spend_forecast import (  # noqa: E402
    backtest_vendors,
    filter_modes,
    forecast_vendors,
    load_transactions,
    vendor_summary,
    weekly_vendor_spend,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Weekly logistics spend forecast per vendor.")
    p.add_argument("--data", default="data/sample_transactions.csv", help="transaction-level CSV")
    p.add_argument("--out", default="outputs")
    p.add_argument("--horizon", type=int, default=C.HORIZON, help="weeks to forecast")
    p.add_argument("--min-weeks", type=int, default=C.MIN_WEEKS, help="history needed per vendor")
    p.add_argument("--test-weeks", type=int, default=C.TEST_WEEKS, help="holdout length")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = filter_modes(load_transactions(args.data))
    weekly = weekly_vendor_spend(df)
    summary = vendor_summary(weekly)
    summary.to_csv(out / "vendor_summary.csv")

    print(f"{len(df):,} air transactions, {weekly['week'].nunique()} weeks, {len(summary)} vendors")

    backtest = backtest_vendors(weekly, args.test_weeks, args.min_weeks)
    backtest.to_csv(out / "backtest.csv", index=False)
    print(f"\nHoldout validation, last {args.test_weeks} weeks (lower is better):")
    numeric = backtest.select_dtypes("number").columns
    fmt = {c: (lambda x: f"{x:.1%}") for c in numeric if c.endswith("WAPE")}
    fmt |= {c: (lambda x: f"{x:,.0f}") for c in numeric if c.endswith(("RMSE", "spend"))}
    print(backtest.to_string(index=False, formatters=fmt))
    for m in ("WAPE", "RMSE"):
        wins = (backtest[f"winner_{m}"] == "prophet").sum()
        print(f"Prophet best by {m}: {wins} of {len(backtest)} vendors")

    forecasts, skipped = forecast_vendors(weekly, args.horizon, args.min_weeks)
    forecasts.to_csv(out / "vendor_forecasts.csv", index=False)

    covered = summary.drop(index=skipped)["share_of_spend"].sum()
    if skipped:
        print(f"\nSkipped (< {args.min_weeks} weeks): {', '.join(skipped)}")
    print(f"Forecast covers {covered:.1%} of historical spend")

    total = forecasts.groupby("ds", as_index=False)[["yhat", "yhat_lower", "yhat_upper"]].sum()
    total.to_csv(out / "total_forecast.csv", index=False)

    history = weekly.groupby("week", as_index=False)["spend"].sum()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(history["week"], history["spend"], label="Historical (all vendors)")
    ax.plot(total["ds"], total["yhat"], label="Forecast (sum of modelled vendors)")
    ax.fill_between(total["ds"], total["yhat_lower"], total["yhat_upper"], alpha=0.2,
                    label="Sum of vendor 80% intervals (indicative)")
    ax.axvline(history["week"].max(), color="red", linestyle="--", label="Forecast start")
    ax.set_title("Total air spend: bottom-up vendor forecast")
    ax.set_ylabel("Weekly spend")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "total_forecast.png", dpi=120)
    print(f"\nResults written to {out.resolve()}")


if __name__ == "__main__":
    main()
