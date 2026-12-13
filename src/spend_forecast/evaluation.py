"""Holdout validation of Prophet against baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data import to_prophet
from .models import fit_predict, moving_average, naive_last, seasonal_naive


def metrics(y_true, y_pred) -> dict[str, float]:
    """Error measures suited to spend series.

    MAPE is reported for comparison with the original notebook, but it is
    unreliable here: weeks with little or no spend make it explode. WAPE
    (total absolute error / total spend) is the main measure.

    RMSE (root mean squared error) is in spend units like MAE, but squares
    each error first, so a few large misses (e.g. an unforecast expedite
    spike) weigh much more than many small ones. RMSE well above MAE means
    the error comes mostly from a few bad weeks.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    nonzero = y_true != 0
    total = np.abs(y_true).sum()
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "WAPE": float(np.abs(err).sum() / total) if total else np.nan,
        "MAPE": float(np.mean(np.abs(err[nonzero] / y_true[nonzero]))) if nonzero.any() else np.nan,
        "bias": float(err.sum() / total) if total else np.nan,
    }


def holdout_compare(
    series: pd.DataFrame, test_weeks: int = C.TEST_WEEKS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on all but the last ``test_weeks`` and score each method.

    ``series`` is a (ds, y) frame. Returns a metrics table (one row per
    method) and the holdout predictions for plotting.
    """
    train, test = series.iloc[:-test_weeks], series.iloc[-test_weeks:]
    _, fc = fit_predict(train, test_weeks)
    prophet_pred = fc.set_index("ds").loc[test["ds"], "yhat"].to_numpy()

    preds = {
        "prophet": prophet_pred,
        "naive_last": naive_last(train["y"], test_weeks),
        "moving_avg_8w": moving_average(train["y"], test_weeks),
    }
    seasonal = seasonal_naive(train["y"], test_weeks)
    if seasonal is not None:
        preds["seasonal_naive"] = seasonal

    table = pd.DataFrame({name: metrics(test["y"], p) for name, p in preds.items()}).T
    predictions = test.assign(**preds)
    return table.sort_values("WAPE"), predictions


def backtest_vendors(
    weekly: pd.DataFrame,
    test_weeks: int = C.TEST_WEEKS,
    min_weeks: int = C.MIN_WEEKS,
) -> pd.DataFrame:
    """Holdout comparison for every vendor with enough history.

    For each metric (WAPE and RMSE) the table gives Prophet's score, the
    best baseline's score and the method that won. The two metrics can
    disagree: a model can be closer on most weeks (lower WAPE) but miss a
    spike badly (higher RMSE).
    """
    rows = []
    for vendor in weekly["vendor"].unique():
        series = to_prophet(weekly, vendor)
        if len(series) < min_weeks:
            continue
        table, _ = holdout_compare(series, test_weeks)
        baselines = table.drop(index="prophet")
        row = {"vendor": vendor, "mean_weekly_spend": series["y"].iloc[-test_weeks:].mean()}
        for m in ("WAPE", "RMSE"):
            row[f"prophet_{m}"] = table.loc["prophet", m]
            row[f"best_baseline_{m}"] = baselines[m].min()
            row[f"winner_{m}"] = table[m].idxmin()
        rows.append(row)
    return pd.DataFrame(rows)
