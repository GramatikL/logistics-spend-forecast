"""Experiment: do trade lanes help explain a vendor's weekly spend?

A lane is an origin region -> destination region pair. For each vendor the
top lanes by spend are kept and the rest grouped as OTHER.

The first version of this experiment used each lane's weekly *spend* as a
Prophet regressor. That leaks the target: the lane amounts add up to the
total being predicted, so the fit looks perfect in-sample, and for the
future the lane amounts are just as unknown as the total. Here the
regressors are lane *shares* (the fraction of the vendor's weekly spend on
each top lane), which describe the vendor's mix without containing the
total. Future shares are set to their recent average.
"""

from __future__ import annotations

import pandas as pd

from . import config as C
from .data import to_prophet
from .evaluation import metrics
from .models import fit_predict


def add_lane(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["lane"] = df[C.ORIGIN_COL].astype(str) + " -> " + df[C.DEST_COL].astype(str)
    return df


def top_lanes(df: pd.DataFrame, n: int = C.TOP_LANES) -> pd.DataFrame:
    """The ``n`` largest lanes by spend for each vendor."""
    lanes = df.groupby([C.VENDOR_COL, "lane"], as_index=False)[C.SPEND_COL].sum()
    lanes["rank"] = lanes.groupby(C.VENDOR_COL)[C.SPEND_COL].rank(method="first", ascending=False)
    lanes["rank"] = lanes["rank"].astype(int)
    return lanes[lanes["rank"] <= n].sort_values([C.VENDOR_COL, "rank"], ignore_index=True)


def lane_shares(df: pd.DataFrame, vendor: str, n: int = C.TOP_LANES) -> pd.DataFrame:
    """Weekly share of a vendor's spend on each of its top lanes.

    Returns ``ds`` plus one column per top lane. OTHER is left out: the
    shares add up to 1, so including every lane would make the regressors
    collinear.
    """
    if "lane" not in df.columns:
        df = add_lane(df)
    vdf = df[df[C.VENDOR_COL] == vendor]
    keep = set(top_lanes(vdf, n)["lane"])
    vdf = vdf.assign(lane=vdf["lane"].where(vdf["lane"].isin(keep), "OTHER"))

    pivot = vdf.pivot_table(index="week", columns="lane", values=C.SPEND_COL, aggfunc="sum", fill_value=0)
    shares = pivot.div(pivot.sum(axis=1), axis=0).fillna(0)
    shares = shares.drop(columns="OTHER", errors="ignore")
    shares.columns = [f"share_{c}" for c in shares.columns]
    return shares.rename_axis("ds").reset_index()


def lane_experiment(
    df: pd.DataFrame,
    weekly: pd.DataFrame,
    vendor: str,
    test_weeks: int = C.TEST_WEEKS,
    recent_weeks: int = 8,
) -> pd.DataFrame:
    """Holdout comparison of Prophet with and without lane-share regressors."""
    series = to_prophet(weekly, vendor)
    shares = lane_shares(df, vendor)
    series = series.merge(shares, on="ds", how="left").fillna(0)
    regs = [c for c in series.columns if c.startswith("share_")]

    train, test = series.iloc[:-test_weeks], series.iloc[-test_weeks:]

    _, base = fit_predict(train[["ds", "y"]], test_weeks)

    future_regs = test[["ds"]].copy()
    for col in regs:
        future_regs[col] = train[col].iloc[-recent_weeks:].mean()
    _, with_lanes = fit_predict(train, test_weeks, regressors=regs, future_regressors=future_regs)

    results = {}
    for name, fc in {"prophet": base, "prophet + lane shares": with_lanes}.items():
        pred = fc.set_index("ds").loc[test["ds"], "yhat"]
        results[name] = metrics(test["y"], pred)
    return pd.DataFrame(results).T
