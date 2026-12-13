"""Prophet models and simple baselines."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from prophet import Prophet

from . import config as C
from .data import to_prophet

# Prophet and cmdstanpy log every fit at INFO level, which floods the output
# when looping over vendors. cmdstanpy resets its own level on first use, so
# its logger is disabled instead.
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").disabled = True


def build_prophet(
    changepoint_prior_scale: float = C.CHANGEPOINT_PRIOR_SCALE,
    yearly_seasonality: bool | str = "auto",
) -> Prophet:
    """Prophet set up for weekly totals.

    Weekly and daily seasonality are off because each point is already a
    weekly sum. Yearly seasonality defaults to "auto", which Prophet only
    turns on with two or more years of history; with ~1.5 years it would
    be fitted from a single cycle and mostly memorise noise.
    """
    return Prophet(
        growth="linear",
        yearly_seasonality=yearly_seasonality,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=changepoint_prior_scale,
    )


def fit_predict(
    history: pd.DataFrame,
    horizon: int,
    model: Prophet | None = None,
    regressors: list[str] | None = None,
    future_regressors: pd.DataFrame | None = None,
) -> tuple[Prophet, pd.DataFrame]:
    """Fit on ``history`` (ds, y[, regressors]) and forecast ``horizon`` weeks.

    Spend cannot be negative, so predictions and intervals are clipped at 0.
    ``future_regressors`` must give a value for every regressor on every
    future date.
    """
    model = model or build_prophet()
    regressors = regressors or []
    for col in regressors:
        model.add_regressor(col)
    model.fit(history[["ds", "y", *regressors]])

    future = model.make_future_dataframe(periods=horizon, freq=C.WEEK_FREQ)
    if regressors:
        known = history[["ds", *regressors]]
        if future_regressors is not None:
            known = pd.concat([known, future_regressors[["ds", *regressors]]])
        future = future.merge(known, on="ds", how="left")
        if future[regressors].isna().any().any():
            raise ValueError("future_regressors does not cover every forecast date")

    forecast = model.predict(future)
    for col in ("yhat", "yhat_lower", "yhat_upper"):
        forecast[col] = forecast[col].clip(lower=0)
    return model, forecast


def forecast_vendors(
    weekly: pd.DataFrame,
    horizon: int = C.HORIZON,
    min_weeks: int = C.MIN_WEEKS,
) -> tuple[pd.DataFrame, list[str]]:
    """Forecast every vendor with enough history (bottom-up approach).

    Returns the future forecasts (ds, vendor, yhat, yhat_lower, yhat_upper)
    and the list of vendors skipped for having less than ``min_weeks`` weeks.
    """
    results, skipped = [], []
    for vendor in weekly["vendor"].unique():
        history = to_prophet(weekly, vendor)
        if len(history) < min_weeks:
            skipped.append(vendor)
            continue
        _, fc = fit_predict(history, horizon)
        fc = fc[fc["ds"] > history["ds"].max()]
        fc = fc[["ds", "yhat", "yhat_lower", "yhat_upper"]].assign(vendor=vendor)
        results.append(fc)
    if not results:
        raise ValueError(f"No vendor has at least {min_weeks} weeks of history")
    return pd.concat(results, ignore_index=True), skipped


# --- Baselines -------------------------------------------------------------
# A forecast is only useful if it beats something simple. These are the
# usual reference points for weekly series.

def naive_last(history: pd.Series, horizon: int) -> np.ndarray:
    """Repeat the last observed week."""
    return np.repeat(history.iloc[-1], horizon)


def moving_average(history: pd.Series, horizon: int, window: int = 8) -> np.ndarray:
    """Repeat the mean of the last ``window`` weeks."""
    return np.repeat(history.iloc[-window:].mean(), horizon)


def seasonal_naive(history: pd.Series, horizon: int, season: int = 52) -> np.ndarray | None:
    """Repeat the same weeks from one year earlier (needs > 1 year of data)."""
    if len(history) < season + horizon:
        return None
    start = len(history) - season
    return history.iloc[start : start + horizon].to_numpy()
