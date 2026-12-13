"""Loading, filtering and weekly aggregation of transaction-level spend."""

from __future__ import annotations

import pandas as pd

from . import config as C


def load_transactions(path: str) -> pd.DataFrame:
    """Read the transaction export and add a ``week`` column (Monday start)."""
    df = pd.read_csv(path)
    missing = {C.DATE_COL, C.VENDOR_COL, C.SPEND_COL} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df[C.DATE_COL] = pd.to_datetime(df[C.DATE_COL])
    df["week"] = df[C.DATE_COL].dt.to_period("W-SUN").dt.start_time
    return df


def filter_modes(
    df: pd.DataFrame,
    modes: tuple[str, ...] = C.MODES,
    include_blank: bool = C.INCLUDE_BLANK_MODE,
) -> pd.DataFrame:
    """Keep only the selected transport modes.

    ``Series.isin([None, ""])`` does not match NaN, so blank modes are
    handled explicitly with ``isna()``.
    """
    if C.MODE_COL not in df.columns:
        return df
    mode = df[C.MODE_COL].astype("string").str.strip().str.upper()
    mask = mode.isin([m.upper() for m in modes])
    if include_blank:
        mask |= mode.isna() | (mode == "")
    return df[mask].copy()


def weekly_vendor_spend(df: pd.DataFrame, fill_missing_weeks: bool = True) -> pd.DataFrame:
    """Total spend per vendor and week, in long format (week, vendor, spend).

    With ``fill_missing_weeks`` a week with no transactions is recorded as
    zero spend, from the vendor's first week to the last week in the data.
    Without it, Prophet would interpolate across those gaps and overstate
    spend for vendors with irregular activity.
    """
    weekly = (
        df.groupby(["week", C.VENDOR_COL], as_index=False)[C.SPEND_COL]
        .sum()
        .rename(columns={C.VENDOR_COL: "vendor", C.SPEND_COL: "spend"})
    )
    if not fill_missing_weeks:
        return weekly.sort_values(["vendor", "week"], ignore_index=True)

    last_week = weekly["week"].max()
    frames = []
    for vendor, g in weekly.groupby("vendor"):
        weeks = pd.date_range(g["week"].min(), last_week, freq=C.WEEK_FREQ)
        g = g.set_index("week").reindex(weeks, fill_value=0.0)
        g["vendor"] = vendor
        frames.append(g.rename_axis("week").reset_index())
    return pd.concat(frames, ignore_index=True)


def vendor_summary(weekly: pd.DataFrame) -> pd.DataFrame:
    """Total and average weekly spend per vendor, largest first."""
    summary = (
        weekly.groupby("vendor")
        .agg(
            total_spend=("spend", "sum"),
            avg_weekly_spend=("spend", "mean"),
            weeks=("week", "nunique"),
            active_weeks=("spend", lambda s: int((s > 0).sum())),
        )
        .sort_values("total_spend", ascending=False)
    )
    summary["share_of_spend"] = summary["total_spend"] / summary["total_spend"].sum()
    return summary


def to_prophet(weekly: pd.DataFrame, vendor: str | None = None) -> pd.DataFrame:
    """Return a two-column (ds, y) frame for one vendor, or for the total."""
    data = weekly if vendor is None else weekly[weekly["vendor"] == vendor]
    series = data.groupby("week", as_index=False)["spend"].sum()
    return series.rename(columns={"week": "ds", "spend": "y"}).sort_values("ds", ignore_index=True)
